import sys, json, collections, math

if len(sys.argv) < 2:
    print("Usage: python nfsp_sanity.py <file.ndjson> [--raises 3,4,5,6,7,8]")
    sys.exit(2)

path = sys.argv[1]
RAISE_IDS = {3,4,5,6,7,8}
for i,a in enumerate(sys.argv[2:]):
    if a.startswith("--raises"):
        try:
            RAISE_IDS = set(int(x) for x in a.split()[1].split(","))
        except Exception:
            pass

def street_of_obs(obs):
    # Ton obs encode la street en one-hot aux 4 premières cases.
    if isinstance(obs, list) and len(obs) >= 4:
        seg = obs[:4]
        m = max(seg)
        if m == 1.0 and seg.count(1.0) == 1:
            ix = seg.index(1.0)
            return ["pre","flop","turn","river"][ix]
    return "pre"

N = 0
done_true = 0
no_ai = 0
ai_hist = collections.Counter()
bucket_hist = collections.Counter()
by_street_counts = {s:0 for s in ["pre","flop","turn","river"]}
by_street_legal = {s:0 for s in ["pre","flop","turn","river"]}
by_street_taken_raise = {s:0 for s in ["pre","flop","turn","river"]}

sample_legal_raise_states = []
sample_taken_raises = []
sample_mask_examples = []

with open(path, "r", encoding="utf-8") as f:
    for line in f:
        try:
            o = json.loads(line)
        except:
            continue
        N += 1
        if o.get("done") is True:
            done_true += 1
            continue

        ai = o.get("action_index", None)
        if ai is None:
            no_ai += 1
        else:
            ai_hist[ai] += 1

        ab = o.get("action_bucket", None)
        if ab is not None:
            bucket_hist[ab] += 1

        st = street_of_obs(o.get("obs"))
        by_street_counts[st] += 1

        mask = o.get("mask")
        legal_any = False
        if isinstance(mask, list) and mask:
            legal_any = any(i < len(mask) and mask[i] == 1 for i in RAISE_IDS)
            if legal_any:
                by_street_legal[st] += 1
                if len(sample_legal_raise_states) < 10:
                    sample_legal_raise_states.append({"street": st, "ai": ai, "mask_len": len(mask)})
            if len(sample_mask_examples) < 5:
                sample_mask_examples.append({"street": st, "mask_raises": {i: (i < len(mask) and mask[i]==1) for i in sorted(RAISE_IDS)}})

        # prise de raise
        if ai in RAISE_IDS:
            by_street_taken_raise[st] += 1
            if len(sample_taken_raises) < 10:
                sample_taken_raises.append({"street": st, "ai": ai})

def pct(x,y): 
    return 0.0 if y==0 else 100.0*x/y

print(f"file={path}")
print(f"lines_total={N}  terminals(done=true)={done_true}  with_no_action_index={no_ai}")
print("\nActionIndex histogram (top 12):")
for k,v in sorted(ai_hist.items(), key=lambda kv:(-kv[1], kv[0]))[:12]:
    print(f"  ai={k:<2}  count={v:<8}  {pct(v, sum(ai_hist.values())):5.2f}%")
if bucket_hist:
    print("\nActionBucket histogram:")
    for k in sorted(bucket_hist):
        print(f"  bucket={k}  count={bucket_hist[k]} ({pct(bucket_hist[k], sum(bucket_hist.values())):.2f}%)")

print("\nBy street counts + legal-raise availability + taken-raises:")
for st in ["pre","flop","turn","river"]:
    t = by_street_counts[st]
    leg = by_street_legal[st]
    tr = by_street_taken_raise[st]
    print(f"  {st:<5} total={t:<7}  legal_raise_any={leg:<7} ({pct(leg,t):5.2f}%)  taken_raise={tr:<7} ({pct(tr,t):5.2f}%)")

print(f"\nRAISE_IDS used: {sorted(RAISE_IDS)}")

print("\nSamples where raise was LEGAL (first 10):")
for s in sample_legal_raise_states:
    print(" ", s)

print("\nSamples of mask raise flags (first 5 lines):")
for s in sample_mask_examples:
    print(" ", s)

print("\nSamples of TAKEN raises (first 10):")
for s in sample_taken_raises:
    print(" ", s)
