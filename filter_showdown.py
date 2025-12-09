import json, sys, os

def keep_non_showdown(src, dst):
    kept = 0
    bad  = 0
    with open(src, "r", encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for line in f:
            try:
                r = json.loads(line)
                # drop terminaux RL
                if r.get("done", False):
                    continue

                o = r.get("obs")
                # garder seulement si obs existe ET indique pre/flop/turn/river (one-hot 4 premières)
                if not isinstance(o, list) or len(o) < 4:
                    continue
                seg = o[:4]
                # doit ressembler à un one-hot avec un max à 1.0 (on ignore showdown même si obs[4] existe)
                if max(seg) != 1.0:
                    continue

                # NE PAS filtrer par action_index ici : on veut garder tout (0..23)
                # si tu veux sanity check :
                ai = r.get("action_index")
                if not isinstance(ai, int) or not (0 <= ai < 24):
                    # certaines lignes (ex: logs BC terminaux) n'ont pas d'action valide → drop
                    continue

                if not line.endswith("\n"):
                    line += "\n"
                g.write(line)
                kept += 1
            except Exception:
                bad += 1
    return kept, bad

def main():
    if len(sys.argv) < 3:
        print("Usage: python filter_showdown.py <src.ndjson> <dst.ndjson>")
        sys.exit(2)
    src, dst = sys.argv[1], sys.argv[2]
    if not os.path.isfile(src):
        print(f"Source introuvable: {src}")
        sys.exit(1)
    kept, bad = keep_non_showdown(src, dst)
    print(f"kept_non_showdown={kept}  bad_lines={bad}  -> {dst}")

if __name__ == "__main__":
    main()
