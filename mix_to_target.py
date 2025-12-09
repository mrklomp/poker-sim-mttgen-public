import json, sys, random

def count_streets(path):
    c = {"pre":0,"flop":0,"turn":0,"river":0}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            o = r.get("obs") or []
            if not (isinstance(o, list) and len(o)>=5): 
                continue
            if   o[0]==1.0: c["pre"]  += 1
            elif o[1]==1.0: c["flop"] += 1
            elif o[2]==1.0: c["turn"] += 1
            elif o[3]==1.0: c["river"]+= 1
    return c

def load_preflop_lines(path, limit=None):
    out=[]
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); o=r.get("obs") or []
            if isinstance(o,list) and len(o)>=5 and o[0]==1.0:
                out.append(line)
                if limit and len(out)>=limit: break
    return out

def main():
    if len(sys.argv)<5:
        print("Usage: python mix_to_target.py <base_known.ndjson> <booster_pre_known.ndjson> <target_postflop_frac> <out.ndjson>")
        sys.exit(2)
    base, booster, tgt_s, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    T = float(tgt_s)  # ex: 0.20

    cb = count_streets(base)
    base_pre  = cb["pre"]
    base_post = cb["flop"]+cb["turn"]+cb["river"]
    # On veut: post / (pre + post) = T  =>  pre_needed = post*(1-T)/T - base_pre
    if T<=0 or base_post==0:
        pre_needed = 0
    else:
        pre_needed = int(round(base_post*(1.0-T)/T - base_pre))
    pre_needed = max(0, pre_needed)

    booster_lines = load_preflop_lines(booster, pre_needed)
    # charge toutes les lignes base
    base_lines=[]
    with open(base, "r", encoding="utf-8") as f:
        base_lines = f.readlines()

    merged = base_lines + booster_lines
    random.seed(123)
    random.shuffle(merged)

    with open(out, "w", encoding="utf-8") as g:
        g.writelines(merged)

    print(f"Base pre={base_pre} post={base_post} | add_pre={len(booster_lines)} -> total={len(merged)}")
    # petit audit rapide
    c = count_streets(out)
    tot = sum(c.values())
    post = c['flop']+c['turn']+c['river']
    pct = 100.0*post/max(1,tot)
    print(f"Final streets pre={c['pre']} flop={c['flop']} turn={c['turn']} river={c['river']} | postflop={pct:.2f}%")

if __name__=="__main__":
    main()

