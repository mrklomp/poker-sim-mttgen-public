# audit_streets.py
import sys, json, os
from collections import Counter

NAMES = {0: "pre", 1: "flop", 2: "turn", 3: "river", -1: "unknown"}

def street_from_obs(obs):
    """
    Détecte la street à partir du one-hot au début de obs.
    Convention: obs[0]=pre, obs[1]=flop, obs[2]=turn, obs[3]=river, obs[4]=showdown (si présent).
    On ignore les lignes showdown (filtrées en amont dans main()).
    """
    try:
        if not isinstance(obs, list) or len(obs) < 4:
            return -1
        seg = obs[:4]  # 0..3 uniquement (pre/flop/turn/river)
        k = max(range(4), key=lambda i: seg[i])
        return k
    except Exception:
        return -1

def is_showdown(obs):
    """Retourne True si la ligne est un showdown (obs[4]==1.0)."""
    return isinstance(obs, list) and len(obs) >= 5 and obs[4] == 1.0

def bucket(ai: int) -> str:
    if ai == 0: return "fold"
    if ai == 1: return "check"
    if ai == 2: return "call"
    if 3 <= ai <= 8: return "raise"   # 3/4/5 = bet, 6/7/8 = raise -> on regroupe
    return "other"

def pct(num, den):
    return (100.0 * num / den) if den else 0.0

def main(path):
    if not os.path.isfile(path):
        print(f"File not found: {path}")
        sys.exit(1)

    total = 0
    bad = 0
    min_ai, max_ai = 10**9, -1

    # compteurs par street
    counts_street = Counter()                   # nb de lignes par street
    by_street = {k: Counter() for k in (0,1,2,3,-1)}  # fold/check/call/raise/other
    raises_street = Counter()                   # nb d'actions 3..8 par street

    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            total += 1
            try:
                r = json.loads(line)
            except Exception:
                bad += 1
                continue

            obs = r.get("obs")

            # sauter showdown pour l'audit
            if is_showdown(obs):
                continue

            ai = r.get("action_index")
            if not (isinstance(ai, int) and 0 <= ai < 24):
                bad += 1
                continue

            # borne min/max action_index vus
            if ai < min_ai: min_ai = ai
            if ai > max_ai: max_ai = ai

            s = street_from_obs(obs)
            counts_street[s] += 1

            b = bucket(ai)
            by_street[s][b] += 1
            if 3 <= ai <= 8:
                raises_street[s] += 1

    base = os.path.basename(path)
    if total == 0 or min_ai == 10**9:
        min_ai = None

    print(f"file={base}  lines={total:,}  min_ai={min_ai}  max_ai={max_ai}  bad_lines={bad}")

    pre   = counts_street[0]
    flop  = counts_street[1]
    turn  = counts_street[2]
    river = counts_street[3]
    unk   = counts_street[-1]
    known = pre + flop + turn + river
    post  = flop + turn + river

    print("\nCounts by street:")
    print(f"pre={pre:,}  flop={flop:,}  turn={turn:,}  river={river:,}  unknown={unk:,}")
    print(f"Postflop total = {post:,}  ({pct(post, known):.2f} % sur lignes connues)")

    print("\nBucket % by street (fold/check/call/raise/other):")
    for s in (0,1,2,3,-1):
        t = counts_street[s]
        if t == 0:
            print(f"{NAMES[s]:6s} {{}}")
            continue
        row = {k: round(100.0 * v / t, 2) for k, v in by_street[s].items()}
        print(f"{NAMES[s]:6s} {row}")

    print("\nRaises (action_index 3..8):")
    rf = pct(raises_street[1], flop)
    rt = pct(raises_street[2], turn)
    rr = pct(raises_street[3], river)
    print(f"flop_raises={raises_street[1]:,} ({rf:.2f} %)  |  "
          f"turn_raises={raises_street[2]:,} ({rt:.2f} %)  |  "
          f"river_raises={raises_street[3]:,} ({rr:.2f} %)")

if __name__ == "__main__":
    f = sys.argv[1] if len(sys.argv) > 1 else r"data\mtt_onavg_balanced_20pct.ndjson"
    main(f)
