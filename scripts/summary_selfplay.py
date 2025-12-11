import argparse
import json
from collections import Counter, defaultdict


STREET_LABELS = ["Preflop", "Flop", "Turn", "River"]


def infer_street_from_obs(obs):
    """
    Replique street_from_obs côté Rust :
    on regarde les 4 premiers elements de obs (one-hot) et on prend l argmax.
    """
    if not isinstance(obs, list) or not obs:
        return "Unknown"

    n = min(len(obs), 4)
    best_idx = 0
    best_val = obs[0] if n > 0 else 0.0
    for i in range(1, n):
        v = obs[i]
        if v > best_val:
            best_val = v
            best_idx = i

    if best_idx < len(STREET_LABELS):
        return STREET_LABELS[best_idx]
    return "Unknown"


def main():
    parser = argparse.ArgumentParser(
        description="Resume chiffre d un fichier NDJSON BC (transitions_mtt) avec tourney_id et streets"
    )
    parser.add_argument(
        "--in",
        dest="path",
        required=True,
        help="Chemin du fichier NDJSON BC (ex: data\\mtt_run2.ndjson)",
    )
    args = parser.parse_args()

    total_lines = 0

    # par tournoi / main
    decisions_per_tourney = defaultdict(int)
    hands_per_tourney = defaultdict(set)
    decisions_per_hand = defaultdict(int)  # clé = (tourney_id, hand_id)

    # seats
    seat_counts = Counter()

    # actions
    action_index_counts = Counter()
    action_human_counts = Counter()

    # terminal
    terminal_true = 0
    terminal_false = 0

    # rewards
    reward_sum = 0.0
    reward_count = 0
    reward_terminal_sum = 0.0
    reward_terminal_count = 0

    # streets
    street_counts = Counter()
    street_nonzero_actions = Counter()

    # agression globale (non-terminal)
    passive_nonterm = 0  # a_idx == 0
    active_nonterm = 0   # a_idx != 0

    with open(args.path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            if not isinstance(obj, dict):
                continue

            total_lines += 1

            t_id = obj.get("tourney_id")
            h_id = obj.get("hand_id")
            seat = obj.get("seat")
            a_idx = obj.get("action_index")
            a_human = obj.get("action_human", "")
            term = bool(obj.get("terminal", False))
            reward = obj.get("reward")
            obs = obj.get("obs")

            # tournois / mains
            if t_id is not None:
                decisions_per_tourney[t_id] += 1
                if h_id is not None:
                    hands_per_tourney[t_id].add(h_id)
                    decisions_per_hand[(t_id, h_id)] += 1

            # seats
            if seat is not None:
                seat_counts[seat] += 1

            # actions
            if a_idx is not None:
                action_index_counts[a_idx] += 1
            if a_human is not None:
                action_human_counts[str(a_human)] += 1

            # terminal
            if term:
                terminal_true += 1
            else:
                terminal_false += 1

            # rewards
            if reward is not None:
                try:
                    r = float(reward)
                except (TypeError, ValueError):
                    r = None
                if r is not None:
                    reward_sum += r
                    reward_count += 1
                    if term:
                        reward_terminal_sum += r
                        reward_terminal_count += 1

            # street (via obs)
            street = infer_street_from_obs(obs)
            street_counts[street] += 1

            # agression (on regarde seulement les non-terminaux, là où une "vraie" décision est prise)
            if not term and a_idx is not None:
                if a_idx == 0:
                    passive_nonterm += 1
                else:
                    active_nonterm += 1
                    street_nonzero_actions[street] += 1

    # ===================== AFFICHAGE =====================
    print("=== Resume self-play BC (poker-sim) ===")
    print(f"Total de lignes (decisions BC): {total_lines}")

    # tournois
    if decisions_per_tourney:
        nb_tourneys = len(decisions_per_tourney)
        avg_decisions_t = total_lines / nb_tourneys if nb_tourneys > 0 else 0.0
        print(f"Tournois distincts (tourney_id): {nb_tourneys}")
        print(f"Decisions BC moyennes par tournoi: {avg_decisions_t:.2f}")

        hands_counts = [len(hs) for hs in hands_per_tourney.values() if hs]
        if hands_counts:
            avg_hands = sum(hands_counts) / len(hands_counts)
            print(f"Mains moyennes par tournoi (d apres BC): {avg_hands:.2f}")
    else:
        print("Aucun champ tourney_id detecte -> ancien format BC ou mauvais fichier.")

    # mains globales
    if decisions_per_hand:
        nb_hands = len(decisions_per_hand)
        avg_decisions_h = total_lines / nb_hands if nb_hands > 0 else 0.0
        print(f"Mains distinctes (tourney_id, hand_id): {nb_hands}")
        print(f"Decisions moyennes par main: {avg_decisions_h:.2f}")
    else:
        print("Aucune paire (tourney_id, hand_id) detectee -> impossible de resumer par main.")

    # terminal
    total_term = terminal_true + terminal_false
    if total_term > 0:
        pct_term = 100.0 * terminal_true / total_term
        print(f"Decisions terminales (terminal=True): {terminal_true} ({pct_term:.1f} %)")
    else:
        print("Aucun champ terminal detecte.")

    # seats
    if seat_counts:
        print("\nRepartition par seat (top 10):")
        for seat, count in sorted(seat_counts.items())[:10]:
            pct = 100.0 * count / total_lines if total_lines > 0 else 0.0
            print(f"  seat {seat}: {count} decisions ({pct:.1f} %)")
    else:
        print("\nAucun champ seat detecte.")

    # actions par index
    if action_index_counts:
        print("\nActions par index (top 10):")
        for idx, count in sorted(action_index_counts.items(), key=lambda x: x[0])[:10]:
            pct = 100.0 * count / total_lines if total_lines > 0 else 0.0
            print(f"  action_index={idx}: {count} decisions ({pct:.1f} %)")
    else:
        print("\nAucun champ action_index detecte.")

    # labels humains
    if action_human_counts:
        print("\nLabels action_human (top 10):")
        for label, count in action_human_counts.most_common(10):
            pct = 100.0 * count / total_lines if total_lines > 0 else 0.0
            safe_label = label.replace("\n", " ")
            print(f"  '{safe_label}': {count} decisions ({pct:.1f} %)")
    else:
        print("\nAucun champ action_human detecte.")

    # agression globale (non-terminaux)
    total_nonterm_decisions = passive_nonterm + active_nonterm
    if total_nonterm_decisions > 0:
        pct_passive = 100.0 * passive_nonterm / total_nonterm_decisions
        pct_active = 100.0 * active_nonterm / total_nonterm_decisions
        print("\nProfil d agression global (non-terminaux, a_idx=0 = passif):")
        print(
            f"  Passif (index=0): {passive_nonterm} decisions ({pct_passive:.1f} %)"
        )
        print(
            f"  Actif  (index!=0): {active_nonterm} decisions ({pct_active:.1f} %)"
        )

    # streets
    if street_counts:
        print("\nRepartition par street (via obs):")
        for street in STREET_LABELS + ["Unknown"]:
            c = street_counts.get(street, 0)
            if c == 0:
                continue
            pct = 100.0 * c / total_lines if total_lines > 0 else 0.0
            nz = street_nonzero_actions.get(street, 0)
            pct_nz = 100.0 * nz / c if c > 0 else 0.0
            print(
                f"  {street}: {c} decisions ({pct:.1f} %), actions_index!=0: {nz} ({pct_nz:.1f} % des decisions de cette street)"
            )

    # rewards
    if reward_count > 0:
        avg_reward = reward_sum / reward_count
        print(f"\nReward moyenne (toutes lignes avec reward): {avg_reward:.6f}")
    else:
        print("\nAucun champ reward exploitable detecte.")

    if reward_terminal_count > 0:
        avg_term_reward = reward_terminal_sum / reward_terminal_count
        print(
            f"Reward moyenne sur decisions terminales (terminal=True): {avg_term_reward:.6f}"
        )


if __name__ == "__main__":
    main()
