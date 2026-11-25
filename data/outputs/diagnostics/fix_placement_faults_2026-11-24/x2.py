import sys,json
sys.path[:0]=[".","tools"]
from diag_placement_rule import load_server
from packages.floor_plate_design import compose as C, place_units as PU
from packages.floorplan_core import graph_tools as G
from shapely.geometry import Polygon
def rooms(st):
    o=[]
    for r in st["plan"]["rooms"]:
        P=Polygon(r["polygon"]); b=P.bounds
        o.append("%s %s %.1fm2 %.2fx%.2f"%(r["id"],r["type"],P.area*324,(b[2]-b[0])*18,(b[3]-b[1])*18))
    return o
if __name__=="__main__":
    S=load_server(); c=S.app.test_client()
    for m in [(1,1,1,0),(1,1,1,1)]:
        rec=c.post("/compose_plate",json={"plate_id":"test-plate-002","mix":dict(zip(("1B1b","2B1b","2B2b","3B2b"),m)),"balcony":True,"options":{"realiser":"relative"}}).get_json()["record"]
        comp=C.from_record(rec); s=comp.slots["u1"]; u=[x for x in comp.assembler["units"] if x["id"]=="u1"][0]
        print("\n##### mix",m,u["type"],"req",s.requirements,"chosen",s.chosen["rank"])
        for rk in (1,3):
            s.chosen={"rank":rk,"mirror":False}; base=PU.base_inputs_for_slot(u,s)
            print("=== rank",rk,"plan",base["fp"].get("id"),[(r["id"],r["label"],"%.1f"%(Polygon(r["polygon"]).area*324)) for r in base["fp"]["rooms"]])
            r=PU.run_unit({"unit_id":"u1","base_inputs":base})
            print(r["status"],r["sensors_before"]["passed"],"->",r["sensors_after"]["passed"],[f["sensor"] for f in r["sensors_after"]["failing"]],"rule steps",r["n_rule_steps"])
            for k in range(len(r["steps"])+1):
                st=G.run_steps(base,r["steps"][:k])
                print(" step",k,json.dumps(r["steps"][k-1]) if k else "start",st["sensors"]["summary"]["passed"]); print("    ",rooms(st)); print("     dropped",st["plan"]["report"].get("dropped"),"split",st["plan"]["report"].get("split_regions"),[(x["sensor"],x["detail"][:150]) for x in st["sensors"]["checks"] if not x["ok"]])
            for x in st["sensors"]["checks"]: print("    ",x["sensor"],x["ok"],x["detail"][:260])
