import json,os,collections
R=json.load(open(os.path.dirname(os.path.abspath(__file__))+"/sw.json"))
print(len(R),"err",sum("err" in o for _,o in R),[o["err"] for _,o in R if "err" in o][:2])
R=[(k,o) for k,o in R if "err" not in o]
ar=lambda o,t:sum(r[2] for r in o["rooms"] if r[1] in t)
def faults(o,lab):
    f=set(); x=o["rooms"]
    for d in o["drop"] or []: f.add("dropped:"+lab.get(str(d).split("/")[0],"?"))
    if o["split"]: f.add("split")
    L=ar(o,("living",));
    # living group incl arms
    for r in x:
        if r[1] in("bathroom",) and L and r[2]>=.9*L: f.add("bath>=0.9liv")
        elif r[1]=="bathroom" and L and r[2]>=.5*L: f.add("bath .5-.9 liv")
        if r[1]=="bathroom" and r[2]>10: f.add("bath>10m2")
        if r[1]=="balcony" and r[2]>12: f.add("bal>12m2")
        if r[1]=="balcony" and L and r[2]>L*.6: f.add("bal>0.6liv")
        if r[1] in("bedroom","master_bedroom") and r[2]<6: f.add("bed<6m2")
        if r[4]>.15: f.add("thin part")
    return f
for n in("start","fix1","fix2"):
    C=collections.Counter(); CP=collections.Counter(); g=0
    for k,o in R:
        f=faults(o[n],o["lab"]); C.update(f)
        if o[n]["g"]: g+=1; CP.update(f)
    print(n,"gates pass",g,"/",len(R)); print("  all  ",dict(C)); print("  passing only",dict(CP))
print("--- kitchens lost & passing")
for k,o in R:
    for n in("start","fix1","fix2"):
        if any("Kitchen" in x for x in faults(o[n],o["lab"])): print(k,n,o[n]["p"],o[n]["g"],o[n]["fail"])
print("--- bed<6 or bal>12")
for k,o in R:
    for n in("start","fix1","fix2"):
        f=faults(o[n],o["lab"])
        if f&{"bed<6m2","bal>12m2"} : print(k,n,o[n]["p"],o[n]["g"],[r[:4] for r in o[n]["rooms"] if r[1] in("bedroom","master_bedroom","balcony")])
print("002 u1 bal:")
for k,o in R:
    if k[0]=="test-plate-002" and k[2] and k[3]=="u1": print(k,{n:(o[n]["p"],o[n]["drop"],sorted(faults(o[n],o["lab"]))) for n in("start","fix1","fix2")})
dr=collections.Counter()
for k,o in R:
    if o["fix1"]["drop"] and not o["start"]["drop"]: dr["fix drops a room"]+=1
    if o["fix1"]["drop"] and o["fix1"]["g"]: dr["drop and full pass"]+=1
print(dr)
