import json, sys, os

if len(sys.argv) < 3:
    print("Usage: python filter_pre_only.py <src.ndjson> <dst.ndjson>")
    sys.exit(2)

src, dst = sys.argv[1], sys.argv[2]
kept = 0
with open(src, "r", encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
    for line in f:
        r = json.loads(line)
        obs = r.get("obs")
        # one-hot: [pre, flop, turn, river, (optionnel showdown)]
        if isinstance(obs, list) and len(obs) >= 1 and obs[0] == 1.0:
            g.write(line)
            kept += 1

print(f"kept_preflop={kept:,}  -> {dst}")
