import argparse
import json
from collections import Counter

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(
        description="Histogramme des actions (action_index) a partir d un NDJSON BC"
    )
    parser.add_argument("--in", dest="path", required=True, help="Fichier NDJSON BC")
    parser.add_argument(
        "--out",
        dest="out",
        required=True,
        help="Fichier de sortie (ex: docs\\actions_hist.png)",
    )
    args = parser.parse_args()

    counts = Counter()
    total = 0

    with open(args.path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue

            a_idx = obj.get("action_index")
            if a_idx is None:
                continue

            counts[a_idx] += 1
            total += 1

    if total == 0:
        print("Aucune action_index trouvee.")
        return

    xs = sorted(counts.keys())
    ys = [counts[x] for x in xs]

    plt.figure()
    plt.bar(xs, ys)
    plt.xlabel("action_index")
    plt.ylabel("compte")
    plt.title(f"Distribution des actions (total = {total} decisions)")
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    plt.close()

    print(f"Histogramme sauvegarde dans: {args.out}")


if __name__ == "__main__":
    main()
