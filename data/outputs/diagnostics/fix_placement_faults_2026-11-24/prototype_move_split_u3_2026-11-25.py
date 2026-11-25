import sys,itertools,time
sys.path[:0]=[".","tools","data/outputs/diagnostics/fix_placement_faults_2026-11-24"]
import sw;G=sw.G;C=sw.C;PU=sw.PU
c=sw.load_server().app.test_client()
d=c.post("/compose_plate",json={"plate_id":"test-plate-002","mix":{"1B1b":1,"2B1b":1,"2B2b":1,"3B2b":0},"balcony":True,"options":{"realiser":"relative"}}).get_json()
comp=C.from_record(d["record"]);comp,_=PU.place_units(comp,workers=1)
u=next(x for x in comp.assembler["units"] if x["id"]=="u3");b,fix,_=PU.start_for_slot(u,comp.slots["u3"])
st=G.run_steps(b,fix);k=18
for r in st["plan"]["rooms"]: 
    xs=[p[0]*k for p in r["polygon"]];ys=[p[1]*k for p in r["polygon"]];print(r["id"],r["type"],"x %.2f-%.2f y %.2f-%.2f"%(min(xs),max(xs),min(ys),max(ys)),len(r["polygon"]),"pts")
print([(e["u"],e["v"],e["connection"]) for e in st["plan"]["edges"]]); print("boundary",[(round(x*k,2),round(y*k,2)) for x,y in b["boundary"]])
print("lines",{a:(v["axis"],v["coord_m"],v["range_m"],v["fixed"]) for a,v in st["observation"]["lines"].items()})
import copy
from packages.floorplan_core import realise_relative as RR
o_t=RR.tagged_lines
def tl(spec,boundary=None):
    r=o_t(spec,boundary)
    for l in spec.get("extra_lines") or []: r[l["axis"]]=sorted(r[l["axis"]]+[(l["coord"],l["id"])])
    return r
RR.tagged_lines=tl
base=G.build_spec(b);ctx=(base["boundary"],base["resolved_types"],base["requirements"])
# 0: existing move_node alone
for nm,pos in (("move_node KIT r_3 to BAL cell centre",[13.65/k,18.83/k]),):
    r=G.run_steps(b,[{"tool":"move_node","params":{"id":"r_3","pos":pos}}]);print(nm,"->",r["log"][-1].get("rejected"))
    try:
        res=G.apply("move_node",base["spec"],{"id":"r_3","pos":pos});print("  lines before",{q:round(v*k,2) for q,v in G.line_positions(base["spec"]).items()},"after",{q:round(v*k,2) for q,v in G.line_positions(res.spec).items()})
    except G.GraphToolRejected as e: print(e.reason)
def build(lines,owner,adj,nodes):
    s=copy.deepcopy(base["spec"])
    for n in s["nodes"]:
        if n["id"] in nodes: n["pos"]=[v/k for v in nodes[n["id"]]]
    s["adjacencies"]=[{"u":u,"v":v,"connection":t,"walls":[]} for u,v,t in adj]
    s["extra_lines"]=[{"id":i,"axis":a,"coord":v/k} for i,a,v in lines]
    s["cell_overrides"]=[{"cell":q,"to":z} for q,z in owner]
    return s
def show(nm,s):
    plan,re,sen=G.realise_and_score(s,base["options"],*ctx);ob=G.observe(s,plan,sen)
    print("\n",nm,sen["summary"],"disp",G.displaced_nodes(s,plan),"missed",plan["report"].get("cell_overrides_missed"))
    for ch in sen["checks"]:
        if not ch["ok"]: print("   FAIL",ch["sensor"],ch["detail"])
    from packages.floorplan_core.placement_agent import _tight_rooms
    print("   under margin",{r:m["side_margin_m"] for r,m in _tight_rooms(ob,plan=plan,spec=s).items()})
    A={}
    for v in plan["rooms"]:
        xs=[a[0]*k for a in v["polygon"]];ys=[a[1]*k for a in v["polygon"]];A[v["id"]]=ob["rooms"][v["id"]]["area_m2"];print("   ",v["id"],v["type"],round(A[v["id"]],1),"x %.2f-%.2f y %.2f-%.2f"%(min(xs),max(xs),min(ys),max(ys)),len(v["polygon"]),"pts")
    print("   BATH/LIV %.2f KIT/LIV %.2f BAL/LIV %.2f"%(A["r_4"]/A["r_2"],A["r_3"]/A["r_2"],A["r_1"]/A["r_2"]),"doors",[d.get("pair") or (d.get("a"),d.get("b")) or d for d in plan["doors"]][:6])
L=lambda y1,y2,y3:[("x1","x",10.6605),("y1","y",y1),("y2","y",y2),("y3","y",y3)]
col=[("xb0:x1,yb0:y1","r_4"),("xb0:x1,y1:y2","r_0"),("xb0:x1,y2:y3","r_0"),("xb0:x1,y3:yb1","r_0")]
R=[(f"{x},{y}",o) for x in("x1:xb1","xb1:xb2") for y,o in(("yb0:y1","r_2"),("y1:y2","r_2"),("y2:y3","r_3"),("y3:yb1","r_1"))]
adj=[("r_0","r_2",1),("r_4","r_2",1),("r_3","r_2",2),("r_0","r_1",1),("r_0","r_4",0),("r_1","r_3",0),("r_0","r_3",0)]
N={"r_3":(13.65,18.6),"r_4":(8.56,15.44),"r_0":(8.56,19.28),"r_1":(12.82,20.3)}
show("A: KIT moved only, freed cell to BATH",build(L(16.1226,17.817,19.45),[("xb0:x1,yb0:y1","r_4"),("xb0:x1,y1:y2","r_4"),("xb0:x1,y2:y3","r_0"),("xb0:x1,y3:yb1","r_0")]+R,adj,{"r_3":N["r_3"],"r_4":(8.56,16.97)}))
show("B: KIT moved, BATH node to the freed cell, lines set",build(L(16.37,17.95,19.45),col+R,adj,N))
for xs_ in(8.6,9.0):
    show(f"C: B + split BATH cell at x={xs_}, outer part to LIV",build(L(16.37,17.95,19.45)+[("x2","x",xs_)],[("xb0:x2,yb0:y1","r_4"),("x2:x1,yb0:y1","r_2")]+col[1:]+R,adj,{**N,"r_4":(7.5,15.44)}))
