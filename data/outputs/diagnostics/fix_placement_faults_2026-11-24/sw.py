import sys,json,os,copy,itertools
sys.path[:0]=[".","tools"]
from concurrent.futures import ProcessPoolExecutor
from diag_placement_rule import load_server
from packages.floor_plate_design import compose as C, place_units as PU
from packages.floorplan_core import graph_tools as G
from shapely.geometry import Polygon
def desc(st,src):
    rs=[]
    for r in st["plan"]["rooms"]:
        P=Polygon(r["polygon"]); b=P.bounds; w,h=(b[2]-b[0])*18,(b[3]-b[1])*18
        # sliver: part narrower than .5 m lost under opening
        op=P.buffer(-.25/18,join_style=2).buffer(.25/18,join_style=2); thin=max(0,(P.area-op.area))*324
        rs.append((r["id"],r["type"],round(P.area*324,1),round(min(w,h),2),round(thin,2)))
    return rs
def job(a):
    k,jb=a
    try:
        r=PU.run_unit(jb); b=jb["base_inputs"]
        r2=PU.run_unit({**jb,"start_steps":r["steps"]})
        out={}
        for n,x in(("start",[]),("fix1",r["steps"]),("fix2",r2["steps"])):
            st=G.run_steps(b,x); out[n]={"rooms":desc(st,0),"p":st["sensors"]["summary"]["passed"],"g":st["sensors"]["summary"]["gates_pass"],"drop":st["plan"]["report"].get("dropped"),"split":st["plan"]["report"].get("split_regions"),"fail":[c["sensor"] for c in st["sensors"]["checks"] if not c["ok"]]}
        out["steps"]=r["steps"]; out["status"]=r["status"]; out["lab"]={str(x["id"]):x["label"] for x in b["fp"]["rooms"]}
        out["steps2"]=r2["steps"]
        return k,out
    except Exception as e: return k,{"err":repr(e)}
if __name__=="__main__":
    S=load_server(); c=S.app.test_client(); J=[];seen=set()
    for pid in [p for p in ("test-plate-002","test-plate-002-2","test-plate-001")]:
        for m in [(1,1,1,0),(1,1,1,1),(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(1,1,0,0),(0,1,1,0),(0,1,1,1),(0,0,1,1)] if pid!="test-plate-001" else [(1,1,1,0),(1,1,1,1)]:
            for bal in (True,False) :
                if not bal and m not in [(1,1,1,0),(1,1,1,1)]: continue
                d=c.post("/compose_plate",json={"plate_id":pid,"mix":dict(zip(("1B1b","2B1b","2B2b","3B2b"),m)),"balcony":bal,"options":{"realiser":"relative"}}).get_json()
                if "record" not in d: continue
                comp=C.from_record(d["record"])
                for u in comp.assembler["units"]:
                    s=comp.slots[u["id"]]
                    for rk in range(1,len(s.candidates)+1):
                        s.chosen={"rank":rk,"mirror":False}; b=PU.base_inputs_for_slot(u,s)
                        key=json.dumps([b["boundary"],b["entrance_point"],b["typed_edges"],b["fp"].get("id")])
                        if key in seen: continue
                        seen.add(key); J.append(((pid,m,bal,u["id"],u["type"],rk),{"unit_id":u["id"],"base_inputs":copy.deepcopy(b)}))
    print(len(J),"cases",flush=True)
    with ProcessPoolExecutor(8) as ex: R=list(ex.map(job,J))
    json.dump(R,open(os.path.dirname(os.path.abspath(__file__))+"/sw.json","w"))
