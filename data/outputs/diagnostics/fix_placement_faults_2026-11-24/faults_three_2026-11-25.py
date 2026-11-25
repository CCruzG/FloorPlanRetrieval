import sys,json,collections
sys.path[:0]=[".","tools","data/outputs/diagnostics/fix_placement_faults_2026-11-24"]
import sw;G=sw.G;C=sw.C;PU=sw.PU
from shapely.geometry import Polygon,Point,LineString
N={json.dumps(k):v for k,v in json.load(open(sys.argv[1]))}
c=sw.load_server().app.test_client();k=18;stat=collections.Counter();seen=set();rows=[]
TR={"hallway","living","dining","entrance","corridor"}
for pid in("test-plate-002","test-plate-002-2","test-plate-001"):
  for m in [(1,1,1,0),(1,1,1,1),(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(1,1,0,0),(0,1,1,0),(0,1,1,1),(0,0,1,1)] if pid!="test-plate-001" else [(1,1,1,0),(1,1,1,1)]:
    for bal in(True,False):
      if not bal and m not in[(1,1,1,0),(1,1,1,1)]: continue
      d=c.post("/compose_plate",json={"plate_id":pid,"mix":dict(zip(("1B1b","2B1b","2B2b","3B2b"),m)),"balcony":bal,"options":{"realiser":"relative"}}).get_json()
      if "record" not in d: continue
      comp=C.from_record(d["record"])
      for u in comp.assembler["units"]:
        s=comp.slots[u["id"]]
        for rk in range(1,len(s.candidates)+1):
          s.chosen={"rank":rk,"mirror":False};b=PU.base_inputs_for_slot(u,s)
          key=json.dumps([b["boundary"],b["entrance_point"],b["typed_edges"],b["fp"].get("id")])
          if key in seen: continue
          seen.add(key);kk=json.dumps([pid,list(m),bal,u["id"],u["type"],rk]);v=N.get(kk)
          if not v: continue
          st=G.run_steps(b,v["steps"]);pl=st["plan"];P={r["id"]:Polygon(r["polygon"]) for r in pl["rooms"]};L={r["id"]:r["type"] for r in pl["rooms"]}
          ok=not v["fix1"]["fail"];e=pl["entrance"]
          if not e: stat["no entrance",ok]+=1;continue
          seg=LineString([(e[0],e[1]),(e[2],e[3])]);ln=seg.length*k
          ov={r:seg.buffer(.03/k).intersection(p).area/(.03/k)/1 for r,p in P.items()}
          sh={r:round(seg.intersection(p.buffer(.02/k)).length*k,2) for r,p in P.items()};sh={r:x for r,x in sh.items() if x>.06}
          sp=len(sh)>1
          lab={L[r] for r in sh}
          stat["entrance spans>1",ok]+=sp;stat["entr at kitchen",ok]+=("kitchen" in lab);stat["n",ok]+=1
          base=lambda r:str(r).split("/")[0]
          E=pl["edges"]
          con=lambda r:[(L[x["v"] if x["u"]==r else x["u"]],x["connection"],x["v"] if x["u"]==r else x["u"]) for x in E if r in(x["u"],x["v"])]
          # balcony
          bb=[(r,{l for l,t,_ in con(r) if t}) for r in P if L[r]=="balcony"]
          for r,ls in bb:
            stat["balconies",ok]+=1
            if ls and ls<={"bathroom"}: stat["BAL only bath",ok]+=1
            if "bathroom" in ls: stat["BAL any bath door",ok]+=1
            if ls and ls<={"kitchen"}: stat["BAL only kit",ok]+=1
            if not ls: stat["BAL none",ok]+=1
            if ls and not ls&{"living","dining","hallway"} : stat["BAL not common",ok]+=1
          for r in P:
            if L[r]!="kitchen": continue
            stat["kitchens",ok]+=1
            cc=con(r);touch=[]
            for l,t,o in cc:
              if l in("living","dining","hallway"):
                w=P[r].boundary.intersection(P[o].buffer(1e-6)).length*k;touch.append((l,o,t,round(w,2)))
            liv=[x for x in touch if x[0] in("living","dining") and x[3]>=1.2]
            if any(x[2]==2 for x in touch): stat["KIT open any",ok]+=1
            if liv and all(x[2]!=2 for x in liv): stat["KIT touches LIV>=1.2 not open to it",ok]+=1
            hal=any(x[0]=="hallway" and x[2]==2 for x in touch)
            if hal and liv and any(x[2]!=2 for x in liv): stat["KIT open to HALL, walled from LIV>=1.2",ok]+=1
            if liv and any(x[2]==2 for x in touch): stat["KIT open & LIV touch",ok]+=1
            kt=touch
          if (pid,list(m),bal,u["id"],rk) in (("test-plate-002",[1,1,1,0],False,"u1",3),("test-plate-002-2",[1,1,1,0],True,"u3",5)):
            print(kk,"steps",v["steps"],"entrance",round(ln,2),sh,[L[r] for r in sh]);print("  kit",kt,"all doors",[(x["u"],L[x["u"]],x["v"],L[x["v"]],x["connection"]) for x in E if x["connection"]],"bal",bb)
            print("  source conns",[(x["u"],x["v"],x["connection"]) for x in b["fp"]["edges"]],[(r["id"],r["label"]) for r in b["fp"]["rooms"]])
          if ok: rows.append((kk,sh,[L[r] for r in sh]))
for q in sorted(stat,key=str): print(q,stat[q])
