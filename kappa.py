"""Cohen's kappa (between raters, and between rounds), accuracy and time from grades.csv."""
import csv, itertools, collections
truth={r["image"]:("ACCEPT" if r["truth"]=="good" else "REJECT") for r in csv.DictReader(open("results_C.csv"))}
D=collections.defaultdict(dict); T=collections.defaultdict(list)
for r in csv.DictReader(open("grades.csv")):
    k=(r["mode"],r["rater"],r["round"]); D[k][r["image"]]=r["decision"]; T[k].append(float(r["seconds"]))
def kappa(a,b):
    ids=sorted(set(a)&set(b)); n=len(ids)
    po=sum(a[i]==b[i] for i in ids)/n
    pe=sum((sum(a[i]==c for i in ids)/n)*(sum(b[i]==c for i in ids)/n) for c in ("ACCEPT","REJECT"))
    return 1.0 if pe==1 else (po-pe)/(1-pe)
for k in sorted(D):
    acc=sum(D[k][i]==truth[i] for i in D[k])/len(D[k])
    print(k,"accuracy %.2f  s/strip %.2f"%(acc,sum(T[k])/len(T[k])))
for x,y in itertools.combinations(sorted(D),2):
    if x[0]!=y[0]: continue
    if x[1]==y[1]: print("intra",x,y,round(kappa(D[x],D[y]),2))
    elif x[2]==y[2]: print("inter",x,y,round(kappa(D[x],D[y]),2))
