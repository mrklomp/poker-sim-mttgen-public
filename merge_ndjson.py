# merge_ndjson.py
import sys, os

def merge(dst, srcs):
    if not srcs:
        print("ERROR: no input files specified.")
        return 1
    for s in srcs:
        if not os.path.isfile(s):
            print(f"ERROR: missing input: {s}")
            return 2

    total_lines = 0
    with open(dst, "w", encoding="utf-8") as g:
        for s in srcs:
            cnt = 0
            with open(s, "r", encoding="utf-8") as f:
                for line in f:
                    g.write(line)
                    cnt += 1
            total_lines += cnt
            print(f"[ok] {s}  lines={cnt:,}")
    print(f"\nmerged -> {dst}  total_lines={total_lines:,}")
    return 0

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python merge_ndjson.py <out.ndjson> <in1.ndjson> <in2.ndjson> [in3 ...]")
        sys.exit(2)
    sys.exit(merge(sys.argv[1], sys.argv[2:]))
