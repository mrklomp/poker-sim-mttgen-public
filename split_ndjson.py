# split_ndjson.py
import sys, json, random

if len(sys.argv) < 4:
    print("Usage: python split_ndjson.py <src.ndjson> <train.ndjson> <val.ndjson> [val_ratio] [seed]")
    sys.exit(2)

src, out_train, out_val = sys.argv[1:4]
val_ratio = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 123
random.seed(seed)

n_train = n_val = 0
with open(src, "r", encoding="utf-8") as f, \
     open(out_train, "w", encoding="utf-8") as tr, \
     open(out_val, "w", encoding="utf-8") as va:
    for line in f:
        # optionnel: sanity JSON sans le reparser inutilement
        try:
            json.loads(line)
        except Exception:
            continue
        if random.random() < val_ratio:
            va.write(line); n_val += 1
        else:
            tr.write(line); n_train += 1

print(f"done. train={n_train:,}  val={n_val:,}")
