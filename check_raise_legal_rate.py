import json, numpy as np

data = r"C:\Users\ROMAN\poker-sim\data\nfsp_rl_iterX_train.ndjson"
raise_ids = [3,4,5,6,7,8]
post = legal = 0

with open(data,"r",encoding="utf-8") as f:
    for i, line in enumerate(f, 1):
        r = json.loads(line)
        if r.get("done"): continue
        obs = r["obs"]
        if sum(obs[1:4]) < 0.5: 
            continue
        post += 1
        m = np.asarray(r["legal_mask"], np.float32)
        if (m[raise_ids] > 0.5).any():
            legal += 1
        if i >= 200000: break

print("postflop samples:", post)
print("raise legal at least one sizing: %.1f%%" % (100*legal/max(1,post)))
