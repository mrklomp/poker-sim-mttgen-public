import sys, json, collections

# Usage: python audit_actions.py input.ndjson [--by-street]
fn = sys.argv[1]
by_street = ("--by-street" in sys.argv)

C = collections.Counter()
S = { "pre": collections.Counter(),
      "flop": collections.Counter(),
      "turn": collections.Counter(),
      "river": collections.Counter() }

def street_of(obs):
    # Si ton format a obs["st"] = "pre"/"flop"/"turn"/"river"
    if isinstance(obs, dict):
        st = obs.get("st")
        if st in S: return st
    return "pre"

with open(fn, "r", encoding="utf-8") as f:
    for line in f:
        try:
            o = json.loads(line)
        except:
            continue
        ai = o.get("action_index")
        if ai is None: 
            continue
        C[ai] += 1
        if by_street:
            st = street_of(o.get("obs", {}))
            S[st][ai] += 1

def dump_counts(title, counter):
    total = sum(counter.values()) or 1
    print(f"\n== {title} ==  n={total}")
    for k in sorted(counter):
        pct = 100.0 * counter[k] / total
        print(f"action_index={k}\tcount={counter[k]}\t{pct:.2f}%")

dump_counts("GLOBAL", C)
if by_street:
    for st in ["pre","flop","turn","river"]:
        dump_counts(st.upper(), S[st])
