import json, sys, collections, os

def main(p):
    if not os.path.isfile(p):
        print("file not found:", p); return
    tot=0; terms=0; nonterms=0
    by_t=collections.Counter()
    for line in open(p,'r',encoding='utf-8'):
        tot+=1
        r=json.loads(line)
        if r.get('done', False):
            terms+=1
            by_t[r['tourney_id']]+=1
        else:
            nonterms+=1
    print(f"lines= {tot}  terminals= {terms}  non_terminals= {nonterms}  distinct_tourneys_term= {len(by_t)}")

if __name__ == "__main__":
    main(sys.argv[1])
