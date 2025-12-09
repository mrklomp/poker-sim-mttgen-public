# shuffle_ndjson.py
import sys, random

def main():
    if len(sys.argv) != 3:
        print("Usage: python shuffle_ndjson.py <src.ndjson> <dst.ndjson>")
        sys.exit(2)
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, "r", encoding="utf-8") as f:
        lines = f.readlines()
    random.shuffle(lines)
    with open(dst, "w", encoding="utf-8") as g:
        g.writelines(lines)
    print(f"shuffled {len(lines):,} -> {dst}")

if __name__ == "__main__":
    main()
