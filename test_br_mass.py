import json, numpy as np, onnxruntime as ort, sys

model = r"C:\Users\ROMAN\poker-sim\br_policy.onnx"
data  = r"C:\Users\ROMAN\poker-sim\data\nfsp_rl_iterX_train.ndjson"  # <-- adapte X

sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
inames = [i.name for i in sess.get_inputs()]
raise_ids = [3,4,5,6,7,8]

def softmax_masked(logits, mask):
    masked = np.where(mask>0.5, logits, -1e30)
    z = masked - masked.max()
    p = np.exp(z); p /= p.sum()
    return p

masses, avail = [], []
with open(data,"r",encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("done"): continue
        obs = r["obs"]
        if sum(obs[1:4]) < 0.5:  # postflop
            continue
        x = np.asarray(obs, np.float32)[None,:]
        m = np.asarray(r["legal_mask"], np.float32)[None,:]
        feeds = {"x" if "x" in inames else "obs": x}
        if "mask" in inames: feeds["mask"] = m
        logits = sess.run(None, feeds)[0][0]
        p = softmax_masked(logits, m[0])

        avail.append(bool((m[0][raise_ids] > 0.5).any()))
        masses.append(float(p[raise_ids].sum()))
        if len(masses) >= 2000:
            break

print("postflop raise availability: %.1f%%" % (100*sum(avail)/max(1,len(avail))))
print("postflop raise mass (model): mean=%.3f  median=%.3f" %
      (float(np.mean(masses)), float(np.median(masses))))
