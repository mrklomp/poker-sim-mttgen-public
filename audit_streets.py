# audit_streets.py (version robuste)
import sys, json, os
from collections import Counter

NAMES = {0: "pre", 1: "flop", 2: "turn", 3: "river", -1: "unknown"}

def street_from_obs(obs):
    """One-hot au début de obs: [pre, flop, turn, river]."""
    try:
        if not isinstance(obs, list) or len(obs) < 4:
            return -1
        seg = obs[:4]
        # en cas d'égalité, max() choisit l'indice le plus petit → OK
        return max(range(4), key=lambda i: seg[i])
    except Exception:
        return -1

def is_showdown(obs):
    """Retourne True si la ligne est un showdown (obs[4]==1.0)."""
    return isinstance(obs, list) and len(obs) >= 5 and obs[4] == 1.0

def bucket_from_row(r):
    """
    0=fold, 1=check, 2=call, 3=raise
    Préfère r['action_bucket'] si présent, sinon déduit depuis action_index.
    """
    b = r.get("action_bucket", None)
    if isinstance(b, int) and b in (0,1,2,3):
        return b, True  # (bucket, from_bucket=True)

    ai = r.get("action_index", None)
    if not (isinstance(ai, int) and 0 <= ai < 24):
        return None, False
    if ai == 0: return 0, False
    if ai == 1: return 1, False
    if ai == 2: return 2, False
    if 3 <= ai <= 8: return 3, False
    return 9, False  # "other" compacté=9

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
    counts_street = Counter()
    by_street = {k: Counter() for k in (0,1,2,3,-1)}  # compte bucket→count
    raises_street = Counter()

    used_bucket_flag = 0
    used_index_flag = 0

    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            total += 1
            try:
                r = json.loads(line)
            except Exception:
                bad += 1
                continue

            obs = r.get("obs")
            if is_showdown(obs):
                continue

            s = street_from_obs(obs)
            counts_street[s] += 1

            b, from_bucket = bucket_from_row(r)
            if b is None:
                bad += 1
                continue
            used_bucket_flag += int(from_bucket)
            used_index_flag  += int(not from_bucket)

            # Stats auxiliaires sur action_index (si présent)
            ai = r.get("action_index", None)
            if isinstance(ai, int):
                min_ai = min(min_ai, ai)
                max_ai = max(max_ai, ai)

            # accumulateur par street
            by_street[s][b] += 1
            if b == 3:  # raises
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

    def nice_row(counter, denom):
        if denom == 0: return {}
        # map compact: 0=fold,1=check,2=call,3=raise,9=other
        labels = {0:"fold",1:"check",2:"call",3:"raise",9:"other"}
        return {labels[k]: round(100.0*v/denom, 2) for k, v in counter.items() if k in labels}

    print("\nBucket % by street (fold/check/call/raise/other):")
    for s in (0,1,2,3,-1):
        t = counts_street[s]
        print(f"{NAMES[s]:6s} {nice_row(by_street[s], t)}")

    print("\nRaises (bucket==3):")
    rf = pct(raises_street[1], flop)
    rt = pct(raises_street[2], turn)
    rr = pct(raises_street[3], river)
    print(f"flop_raises={raises_street[1]:,} ({rf:.2f} %)  |  "
          f"turn_raises={raises_street[2]:,} ({rt:.2f} %)  |  "
          f"river_raises={raises_street[3]:,} ({rr:.2f} %)")

    print("\nDiagnostics:")
    print(f"used action_bucket: {used_bucket_flag:,}  |  fallback action_index: {used_index_flag:,}")

if __name__ == "__main__":
    f = sys.argv[1] if len(sys.argv) > 1 else r"data\mtt_onavg_balanced_20pct.ndjson"
    main(f)
