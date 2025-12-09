import json, sys, random, collections

if len(sys.argv)<5:
    print("Usage: python split_rl_by_tourney.py <src> <train> <val> <val_ratio> [seed]")
    sys.exit(2)

src, out_train, out_val, val_ratio = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
seed = int(sys.argv[5]) if len(sys.argv)>5 else 123
random.seed(seed)

episodes = collections.defaultdict(list)  # key=(tourney_id) -> list[rows]
with open(src,'r',encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        tid = int(r.get("tourney_id", -1))
        if tid<0: 
            continue
        episodes[tid].append(line)

keys = list(episodes.keys())
random.shuffle(keys)
cut = int(len(keys)*(1.0-val_ratio))
train_keys = set(keys[:cut])

with open(out_train,'w',encoding='utf-8') as tr, open(out_val,'w',encoding='utf-8') as va:
    ntr=nva=0
    for k in keys:
        dst = tr if k in train_keys else va
        for ln in episodes[k]:
            dst.write(ln)
            if k in train_keys: ntr+=1
            else: nva+=1

print(f"episodes={len(keys)}  train_lines={ntr}  val_lines={nva}")
