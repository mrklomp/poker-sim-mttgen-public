import json, sys, os, random

def street_from_obs(obs):
    # one-hot obs[0..4] : 0=pre, 1=flop, 2=turn, 3=river, 4=showdown
    if not isinstance(obs, list) or len(obs) < 5:
        return -1
    i = max(range(5), key=lambda k: obs[k])
    return i  # 0..4

def count_by_street(path):
    pre=flop=turn=river=sd=unk=0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                r=json.loads(line)
                s = street_from_obs(r.get("obs"))
                if s==0: pre+=1
                elif s==1: flop+=1
                elif s==2: turn+=1
                elif s==3: river+=1
                elif s==4: sd+=1
                else: unk+=1
            except Exception:
                pass
    return pre, flop, turn, river, sd, unk

def reservoir_sample_pre(path, k, seed=12345):
    """Renvoie une liste de K lignes PRE-FLOP (s=0) tirées uniformément
       sans tout charger en mémoire (réservoir)."""
    random.seed(seed)
    res = []
    n_seen = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                if street_from_obs(r.get("obs")) != 0:
                    continue
            except Exception:
                continue
            n_seen += 1
            if len(res) < k:
                res.append(line)
            else:
                j = random.randint(1, n_seen)
                if j <= k:
                    res[j-1] = line
    return res, n_seen

def main():
    if len(sys.argv) < 5:
        print("Usage: python merge_with_preonly.py <natural.ndjson> <preonly.ndjson> <out.ndjson> <target_postflop_fraction>")
        sys.exit(2)
    natural, preonly, out_path, target_str = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    T = float(target_str)
    if not (0.0 < T < 1.0):
        print("target_postflop_fraction doit être dans (0,1). Ex: 0.25")
        sys.exit(2)
    if not os.path.isfile(natural):
        print("Introuvable:", natural); sys.exit(1)
    if not os.path.isfile(preonly):
        print("Introuvable:", preonly); sys.exit(1)

    # 1) Comptage du dataset “naturel”
    pre_nat, flop, turn, river, sd, unk = count_by_street(natural)
    post_nat = flop + turn + river
    tot_nat = pre_nat + post_nat + sd + unk
    print(f"[natural] total={tot_nat:,}  pre={pre_nat:,}  post={post_nat:,}  (flop={flop:,} turn={turn:,} river={river:,}) sd={sd:,} unk={unk:,}")

    # 2) Préflop total requis pour atteindre T
    pre_total_needed = int(round(post_nat * (1.0 - T) / T))
    add_needed = max(0, pre_total_needed - pre_nat)
    print(f"Target postflop={T:.2%}  => pre_total_needed={pre_total_needed:,}  -> pre_to_add={add_needed:,}")

    if add_needed == 0:
        print("Pas besoin d’ajouter de préflop. On recopie juste le natural.")
        with open(out_path, "w", encoding="utf-8") as g, open(natural,"r",encoding="utf-8") as f:
            for line in f:
                g.write(line)
        print("OK:", out_path)
        return

    # 3) Échantillonner K préflop depuis le fichier pre-only
    sample_lines, seen = reservoir_sample_pre(preonly, add_needed, seed=777777)
    if len(sample_lines) < add_needed:
        print(f"Attention: préflop dispo ({len(sample_lines):,}/{add_needed:,}) insuffisant (dans pre-only: vus_pre={seen:,}). On prendra tout ce qu’on a.")
    print(f"Sampled_pre={len(sample_lines):,} (sur {seen:,} lignes pre-only scannées)")

    # 4) Écrire le merged (pas besoin de shuffle si ton dataloader shuffle)
    with open(out_path, "w", encoding="utf-8") as g:
        # a) toutes les lignes du natural (pré + post)
        with open(natural, "r", encoding="utf-8") as f_nat:
            for line in f_nat:
                g.write(line)
        # b) l’échantillon pre-only
        for line in sample_lines:
            g.write(line)

    print("Écrit:", out_path)
    # 5) Petit récap
    pre_new = pre_nat + len(sample_lines)
    post_new = post_nat
    tot_new = pre_new + post_new
    post_frac = post_new / max(1, tot_new)
    print(f"[merged] total={tot_new:,}  pre={pre_new:,}  post={post_new:,}  => postflop={post_frac:.2%}")

if __name__ == "__main__":
    main()
