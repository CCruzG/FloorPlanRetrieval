import sys
sys.path[:0]=[".","tools"]
from diag_placement_rule import load_server
from packages.floor_plate_design import compose as C
if __name__=="__main__":
    S=load_server(); c=S.app.test_client()
    cases=[("test-plate-001",(1,1,1,0),True),("test-plate-001",(1,1,1,1),False),("test-plate-002",(1,1,1,1),False),("test-plate-002",(1,1,1,0),True)]
    for pid,m,b in cases:
        body={"plate_id":pid,"mix":dict(zip(("1B1b","2B1b","2B2b","3B2b"),m)),"balcony":b,"options":{"realiser":"relative"}}
        for n in (3,):
            C.TRIAL_N=n
            rec=c.post("/compose_plate",json=body).get_json()["record"]
            p=c.post("/compose_plate/place",json={"record":rec}).get_json()
            print(pid,m,"bal",b,"TRIAL_N",n,"wall %.0fs"%p["wall_s"])
            for u in p["units"]:
                a,z=u["sensors_before"],u["sensors_after"]
                print("   ",u["unit_id"],"rank",rec["slots"][u["unit_id"]]["chosen"]["rank"],u["status"],a and a["passed"],"->",z and z["passed"],[f["sensor"] for f in (z or {}).get("failing",[])],[ (s["tool"],s["params"]) for s in u["steps"]],u["error"] or "",flush=True)
