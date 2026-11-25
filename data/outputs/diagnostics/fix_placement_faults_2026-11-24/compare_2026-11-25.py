import json,collections,sys
O={json.dumps(k):v for k,v in json.load(open("data/outputs/diagnostics/fix_placement_faults_2026-11-24/sw.json"))}
N={json.dumps(k):v for k,v in json.load(open(sys.argv[1]))}
print(len(O),len(N),"err",[v for v in N.values() if "err" in v][:2], "same keys",O.keys()==N.keys())
def full(v): return not v["fix1"]["fail"]
def lost(v): return len(v["fix1"]["drop"])>0
for nm,D in (("old",O),("new",N)):
    X=list(D.values())
    print(nm,"full",sum(map(full,X)),"lost",sum(map(lost,X)),"full&lost",sum(full(v) and lost(v) for v in X),"needs_model",sum(v["status"]=="needs_model" for v in X),
     "bad set_t",sum(any(s["tool"]=="set_t" and not 0<=s["params"]["t"]<=1 for s in v["steps"]) for v in X),
     "status",collections.Counter(v["status"] for v in X))
    def A(v,t): return sum(r[2] for r in v["fix1"]["rooms"] if r[1]==t)
    P=[v for v in X if full(v)]
    print("  of passes BAL>12",sum(any(r[1]=="balcony" and r[2]>12 for r in v["fix1"]["rooms"]) for v in P),"BATH>10",sum(any(r[1]=="bathroom" and r[2]>10 for r in v["fix1"]["rooms"]) for v in P))
    print("  bath/liv>.4",sum(A(v,"living")>0 and max([r[2] for r in v["fix1"]["rooms"] if r[1]=="bathroom"] or [0])/A(v,"living")>.4 for v in P))
L=[k for k in O if full(O[k]) and not full(N[k])];G=[k for k in O if full(N[k]) and not full(O[k])]
print("lost passes",len(L));
for k in L: print(" ",k,"oldlost",lost(O[k]),"fail now",N[k]["fix1"]["fail"],"old tools",[s["tool"] for s in O[k]["steps"]])
print("gained",G)
print("start fails",collections.Counter(f for v in N.values() for f in v["start"]["fail"]))
print("fix fails",collections.Counter(f for v in N.values() for f in v["fix1"]["fail"]))
for k in O:
    if k.startswith('["test-plate-002-2", [1, 1, 1, 0], true, "u1"'): print(k,"NEW",N[k]["fix1"]["rooms"],N[k]["fix1"]["p"],N[k]["fix1"]["fail"],[s["tool"] for s in N[k]["steps"]])
