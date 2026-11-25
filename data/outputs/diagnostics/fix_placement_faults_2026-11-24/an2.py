import json,os
R=json.load(open(os.path.dirname(os.path.abspath(__file__))+"/sw.json"))
for k,o in R:
    if o["fix1"]["g"] and (o["fix1"]["drop"]): print("DROP+PASS",k,[(d,o["lab"].get(d.split("/")[0])) for d in o["fix1"]["drop"]],[ (s["tool"]) for s in o["steps"]])
m=s=0;C={}
for k,o in R:
    t=sum(1 for r in o["fix1"]["rooms"] if r[3]<.5); m+=t>0; s+=t>0 and o["fix1"]["g"]
    # which step tool causes the drop is unknown here: count cases with no swap in steps
print("a room with min side <0.5m",m,"passing",s)
# bal missing vs required, passing
req=[(k,o) for k,o in R if k[2]]
from collections import Counter
for lab in("balcony","kitchen","bathroom","living"):
    print(lab,"absent at fix1",sum(not any(r[1]==lab for r in o["fix1"]["rooms"]) for k,o in (req if lab=="balcony" else R)),"and passing",sum(not any(r[1]==lab for r in o["fix1"]["rooms"]) and o["fix1"]["g"] for k,o in (req if lab=="balcony" else R)),"absent at start",sum(not any(r[1]==lab for r in o["start"]["rooms"]) for k,o in (req if lab=="balcony" else R)))
bl=[(k,max(r[2] for r in o["fix1"]["rooms"] if r[1]=="bathroom")/max(1e-6,sum(r[2] for r in o["fix1"]["rooms"] if r[1]=="living"))) for k,o in R if o["fix1"]["g"] and any(r[1]=="bathroom" for r in o["fix1"]["rooms"])]
print("passing w bath",len(bl),"over .4",sum(x>.4 for _,x in bl),"over .5",sum(x>.5 for _,x in bl),sorted(round(x,2) for _,x in bl)[-8:]); print([b for b in bl if b[1]>.8])
