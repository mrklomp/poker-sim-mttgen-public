import argparse
import json
from collections import Counter, defaultdict


def main():
    parser = argparse.ArgumentParser(
        description="Resume chiffre d un fichier NDJSON RL (nfsp_rl.ndjson, format poker-sim)"
    )
    parser.add_argument(
        "--in",
        dest="path",
        required=True,
        help="Chemin du fichier NDJSON RL (ex: nfsp_rl.ndjson)",
    )
    args = parser.parse_args()

    total_lines = 0

    # par tournoi
    decisions_per_tourney = defaultdict(int)
    hands_per_tourney = defaultdict(set)
    term_per_tourney = defaultdict(int)
    reward_per_tourney = defaultdict(float)
    reward_steps_per_tourney = defaultdict(int)

    # par seat
    seat_counts = Counter()

    # par action_index
    action_index_counts = Counter()

    done_true = 0
    done_false = 0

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

            # champs de base
            t_id = obj.get("tourney_id")
            h_id = obj.get("hand_id")
            seat = obj.get("seat")
            a_idx = obj.get("action_index")
            reward = obj.get("reward")
            done = bool(obj.get("done", False))

            if t_id is not None:
                decisions_per_tourney[t_id] += 1
                if h_id is not None:
                    hands_per_tourney[t_id].add(h_id)
                if done:
                    term_per_tourney[t_id] += 1
                # rewards par tournoi
                try:
                    r = float(reward)
                except (TypeError, ValueError):
                    r = None
                if r is not None:
                    reward_per_tourney[t_id] += r
                    reward_steps_per_tourney[t_id] += 1

            # seat
            if seat is not None:
                seat_counts[seat] += 1

            # action
            if a_idx is not None:
                action_index_counts[a_idx] += 1

            # done global
            if done:
                done_true += 1
            else:
                done_false += 1

    # ===================== AFFICHAGE =====================
    print("=== Resume self-play RL (poker-sim) ===")
    print(f"Total de lignes RL: {total_lines}")

    if decisions_per_tourney:
        nb_tourneys = len(decisions_per_tourney)
        avg_decisions = total_lines / nb_tourneys if nb_tourneys > 0 else 0.0
        print(f"Tournois distincts (tourney_id): {nb_tourneys}")
        print(f"Decisions RL moyennes par tournoi: {avg_decisions:.2f}")

        # mains par tournoi (approx)
        hands_counts = [len(hs) for hs in hands_per_tourney.values() if hs]
        if hands_counts:
            avg_hands = sum(hands_counts) / len(hands_counts)
            print(f"Mains moyennes par tournoi (d apres RL): {avg_hands:.2f}")
    else:
        print("Aucun champ tourney_id detecte dans le fichier RL -> tu ne lis peut-etre pas le bon fichier ?")

    total_done = done_true + done_false
    if total_done > 0:
        pct_done = 100.0 * done_true / total_done
        print(f"\nTransitions terminales (done=True): {done_true} ({pct_done:.1f} %)")
    else:
        print("\nAucun champ done detecte.")

    # seats
    if seat_counts:
        print("\nRepartition RL par seat (top 10):")
        for seat, count in sorted(seat_counts.items())[:10]:
            pct = 100.0 * count / total_lines if total_lines > 0 else 0.0
            print(f"  seat {seat}: {count} transitions RL ({pct:.1f} %)")
    else:
        print("\nAucun champ seat detecte.")

    # actions index
    if action_index_counts:
        print("\nActions RL par index (top 10):")
        for idx, count in sorted(action_index_counts.items(), key=lambda x: x[0])[:10]:
            pct = 100.0 * count / total_lines if total_lines > 0 else 0.0
            print(f"  action_index={idx}: {count} transitions RL ({pct:.1f} %)")
    else:
        print("\nAucun champ action_index detecte.")

    # rewards par tournoi: moyenne des steps avec reward
    if reward_per_tourney:
        print("\nReward moyenne par tournoi (sur steps RL qui portent un reward):")
        for t_id, total_r in list(reward_per_tourney.items())[:5]:
            cnt = reward_steps_per_tourney[t_id]
            avg_r = total_r / cnt if cnt > 0 else 0.0
            print(f"  tourney_id={t_id}: reward_moy={avg_r:.6f} (steps={cnt})")


if __name__ == "__main__":
    main()
