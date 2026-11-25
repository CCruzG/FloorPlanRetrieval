import json,os
R=json.load(open(os.path.dirname(os.path.abspath(__file__))+"/sw.json"))
def out(o): return any(s["tool"]=="set_t" and not 0<=s["params"]["t"]<=1 for s in o["steps"])
a=[o for _,o in R if out(o)]; d=[o for _,o in R if o["fix1"]["drop"]]
print("cases with t outside 0..1",len(a),"of",len(R),"; dropped",len(d),"dropped with out-of-range",sum(out(o) for o in d),"; out-of-range & pass",sum(o["fix1"]["g"] for o in a))
print("dropped w/o out of range:",[[ (s["tool"]) for s in o["steps"]] for o in d if not out(o)])
ms=lambda o,n:{r[0]:r for r in o[n]["rooms"]}
MIN={"living":15,"master_bedroom":12,"bedroom":9,"kitchen":6,"bathroom":3.5}
c=w=0
for k,o in R:
    if o["fix1"]["g"]: continue
    c+=1
    defi=lambda n:sum(max(0,MIN[r[1]]-r[2]) for r in o[n]["rooms"] if r[1] in MIN)
    w+= defi("fix1")>defi("start")+.5 and o["fix1"]["p"]>o["start"]["p"]
print("not passing",c,"kept plan scores higher but total area shortfall is larger by >0.5 m2:",w)
print("pass after fix1",sum(o["fix1"]["g"] for _,o in R),"of which drop",sum(bool(o["fix1"]["drop"]) and o["fix1"]["g"] for _,o in R))
cl=[k for k,o in R if o["fix1"]["g"] and not o["fix1"]["drop"]]; print("clean of drops",len(cl))
