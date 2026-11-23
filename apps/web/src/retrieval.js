import { ABBR, ROOM_GROUPS, ROOM_TYPES } from './constants.js';
import { createAdaptedResults, createFitModeState, createResultSelectionState } from './queryState.js';
import { bdryCenter } from './geometry.js';

const FIT_ORDER=[
  new Set([1,5,7]),
  new Set([3]),
  new Set([2]),
  new Set([6,8,9,10,11]),
  new Set([0,4]),
];

function bdryHalfPlanes(boundaryVerts){
  const bn=boundaryVerts.length;
  const cenB=bdryCenter(boundaryVerts);
  const hp=[];
  for(let i=0;i<bn;i++){
    const a=boundaryVerts[i],b=boundaryVerts[(i+1)%bn];
    const dx=b[0]-a[0],dy=b[1]-a[1],len=Math.hypot(dx,dy);
    if(len<1e-10)continue;
    let nx=dy/len,ny=-dx/len;
    if(nx*(cenB[0]-a[0])+ny*(cenB[1]-a[1])<0){nx=-nx;ny=-ny;}
    hp.push({nx,ny,c:nx*a[0]+ny*a[1]});
  }
  return hp;
}

function edgePush(origPoly,halfPlanes,startTx,startTy){
  let tx=startTx,ty=startTy;
  for(let iter=0;iter<40;iter++){
    let worstViol=0,wnx=0,wny=0;
    for(const {nx,ny,c} of halfPlanes){
      for(const v of origPoly){
        const viol=c-(nx*(v[0]+tx)+ny*(v[1]+ty));
        if(viol>worstViol){worstViol=viol;wnx=nx;wny=ny;}
      }
    }
    if(worstViol<1e-8)break;
    tx+=wnx*worstViol;
    ty+=wny*worstViol;
  }
  return [tx,ty];
}

function polyCentroid2(poly){
  return [
    poly.reduce((s,v)=>s+v[0],0)/poly.length,
    poly.reduce((s,v)=>s+v[1],0)/poly.length,
  ];
}

function poly2Dist(a,b){
  const [ax,ay]=polyCentroid2(a),[bx,by]=polyCentroid2(b);
  return Math.hypot(ax-bx,ay-by);
}

export function fitPlanLocal(fp,boundaryVerts){
  const rooms=JSON.parse(JSON.stringify(fp.rooms||[]));
  const stats={moved:0,skipped:0,no_fit:0};
  const origPolys=rooms.map((r)=>r.polygon||[]);
  const placed=new Array(rooms.length).fill(null);
  const hp=bdryHalfPlanes(boundaryVerts);

  for(const typeSet of FIT_ORDER){
    const indices=[];
    for(let i=0;i<rooms.length;i++){
      const rt=rooms[i].source_type??rooms[i].type??-1;
      if(typeSet.has(rt))indices.push(i);
    }

    for(const idx of indices){
      const room=rooms[idx];
      const origPoly=origPolys[idx];
      if(!origPoly||origPoly.length<3){room.fitted=false;room.fit_reason='no_poly';continue;}

      let startTx=0,startTy=0,bestDist=Infinity;
      for(let j=0;j<rooms.length;j++){
        if(!placed[j]||!origPolys[j])continue;
        const d=poly2Dist(origPoly,origPolys[j]);
        if(d<bestDist){bestDist=d;[startTx,startTy]=placed[j];}
      }

      const [tx,ty]=edgePush(origPoly,hp,startTx,startTy);
      if(Math.abs(tx)>1e-8||Math.abs(ty)>1e-8){
        room.polygon=origPoly.map((v)=>[v[0]+tx,v[1]+ty]);
        room.fitted=true;
        room.fit_offset=[tx,ty];
        stats.moved++;
      }else{
        room.fitted=true;
      }
      placed[idx]=[tx,ty];
    }
  }
  return {fp:{...fp,rooms},stats};
}

export async function fetchWithCache(url,{cacheName,fetchImpl=fetch}={}){
  if(!cacheName||!('caches' in window)){
    const resp=await fetchImpl(url);
    if(!resp.ok)throw new Error(`Fetch failed for ${url} (${resp.status})`);
    return resp;
  }

  const store=await caches.open(cacheName);
  const hit=await store.match(url);
  if(hit)return hit;

  const resp=await fetchImpl(url);
  if(!resp.ok)throw new Error(`Fetch failed for ${url} (${resp.status})`);
  store.put(url,resp.clone());
  return resp;
}

export async function clearNamedCache(cacheName){
  if(!cacheName||!('caches' in window))return;
  await caches.delete(cacheName);
}

export async function postJsonWithTimeout(url,payload,{timeoutMs=15000,fetchImpl=fetch}={}){
  const controller=new AbortController();
  const timeoutId=setTimeout(()=>controller.abort(),timeoutMs);
  try{
    const resp=await fetchImpl(url,{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify(payload),
      signal:controller.signal,
    });
    if(!resp.ok)throw new Error(`server returned ${resp.status}`);
    const data=await resp.json();
    return {resp,data};
  }finally{
    clearTimeout(timeoutId);
  }
}

export function setStatusUI(msg,cls='',doc=document){
  const el=doc.getElementById('hdr-status');
  if(!el)return;
  el.textContent=msg;
  el.className=cls;
}

export function checkReadyState({closed,boundary},doc=document){
  // Retrieval runs entirely server-side (canonical retrieval-prototype
  // module + rplan_index_v5.npz — 2026-08-10) — no client-side index
  // needed to enable the button.
  const btn=doc.getElementById('run-btn');
  if(!btn)return;
  btn.disabled=!(closed&&boundary.length>=3);
}

export function tryFinalizeIndex({db,onReady,onError,doc=document}){
  if(!db._raw||!db.names)return false;
  const count=db.names.length;
  db.dim=db._raw.length/count;
  if(!Number.isInteger(db.dim)){
    onError?.('index size mismatch');
    return false;
  }
  db.descs=db._raw;
  const idxEl=doc.getElementById('s-idx');
  if(idxEl)idxEl.textContent=count.toLocaleString()+' · dim '+db.dim;
  const stEl=doc.getElementById('idx-st');
  if(stEl){
    stEl.textContent=count.toLocaleString()+' plans indexed';
    stEl.style.color='var(--green)';
  }
  onReady?.();
  return true;
}

export function setupDropZone(dzId,inpId,lblId,handler,doc=document){
  const dz=doc.getElementById(dzId);
  const inp=doc.getElementById(inpId);
  const lbl=doc.getElementById(lblId);
  if(!dz||!inp||!lbl)return;
  dz.addEventListener('dragover',(e)=>{e.preventDefault();dz.classList.add('over');});
  dz.addEventListener('dragleave',()=>dz.classList.remove('over'));
  dz.addEventListener('drop',(e)=>{e.preventDefault();dz.classList.remove('over');handler(e.dataTransfer.files,lbl);});
  inp.addEventListener('change',(e)=>handler(e.target.files,lbl));
}

export async function autoLoadIndex({db,setStatus,tryFinalise,doc=document,fetchImpl=fetch}){
  setStatus('auto-loading…','warn');

  try{
    const idxResp=await fetchImpl('index.bin');
    if(!idxResp.ok)throw new Error();
    db._raw=new Float32Array(await idxResp.arrayBuffer());
    const binLbl=doc.getElementById('lbl-bin');
    if(binLbl)binLbl.textContent='index.bin ✓';
  }catch(_err){
    setStatus('index.bin not found — load manually','err');
    return false;
  }

  try{
    const namesResp=await fetchImpl('index_names.json');
    if(!namesResp.ok)throw new Error();
    db.names=await namesResp.json();
    const nmsLbl=doc.getElementById('lbl-nms');
    if(nmsLbl)nmsLbl.textContent='index_names.json ✓';
  }catch(_err){
    setStatus('index_names.json not found — load manually','err');
    return false;
  }

  tryFinalise();
  const plsLbl=doc.getElementById('lbl-pls');
  if(plsLbl)plsLbl.textContent='plans load on demand ✓';
  return true;
}

export async function runRetrievalFlow({
  closed,
  boundary,
  entrance,
  req,
  params,
  setStatus,
  applyServerPlans,
  afterRender,
  checkReady,
  typedEdges=[],
  doc=document,
}){
  // Retrieval always runs through the backend now (canonical
  // retrieval-prototype module — 2026-08-10). No client-side fallback:
  // the app previously had a divergent local reimplementation that
  // silently kicked in whenever the server was unreachable, which is
  // exactly the drift this decision was meant to eliminate.
  if(!closed||boundary.length<3)return;
  setStatus('retrieving…','warn');
  const runBtn=doc.getElementById('run-btn');
  if(runBtn)runBtn.disabled=true;
  const body={
    boundary:boundary.map(({x,y})=>[x,y,0,0]),
    entrance_point:entrance?[entrance.x,entrance.y]:null,
    requirements:req,
    topn:params.topn,
    shape_w:params.shape_w,
    ent_w:params.ent_w,
    room_w:params.room_w,
    // Step 1 (topology → generate → select): the target's typed edges drive the
    // topology re-rank's perimeter-ring alignment (sparse; backend defaults rest).
    typed_edges:typedEdges,
  };
  try{
    const {data}=await postJsonWithTimeout('/retrieve',body,{timeoutMs:15000});
    if(data.error)throw new Error(data.error);
    applyServerPlans(data.plans);
    setStatus(`top ${data.count} retrieved`,'ok');
    const resultCountEl=doc.getElementById('result-count');
    if(resultCountEl)resultCountEl.textContent=data.count+' results';
    afterRender?.();
  }catch(err){
    console.error('Retrieval failed:',err);
    setStatus(`retrieval failed — is the backend running? (${err.message})`,'err');
  }finally{
    checkReady?.();
    if(runBtn)runBtn.disabled=!(closed&&boundary.length>=3);
  }
}

export function roomSummary(fp){
  const rooms=fp?.rooms||[];
  const cnt={};
  ROOM_GROUPS.forEach((g)=>{cnt[g.name]=0;});
  rooms.forEach((r)=>{
    const st=r.source_type??r.type;
    ROOM_GROUPS.forEach((g)=>{if(g.set.has(st))cnt[g.name]++;});
  });
  return ROOM_GROUPS.filter((g)=>cnt[g.name]>0).map((g)=>`${ABBR[g.name]}:${cnt[g.name]}`).join('  ')||'—';
}

// Count line of a retrieved plan: "Bed 2 · Bath 1 · Kit 1 · Liv 1" (master bedrooms count as bedrooms).
const COUNT_ABBR=[['bedroom','Bed'],['bathroom','Bath'],['kitchen','Kit'],['living','Liv'],['dining','Din'],['study','Stu'],['balcony','Bal'],['storage','Sto']];
const COUNT_KIND_BY_NAME={LivingRoom:'living',MasterRoom:'bedroom',Kitchen:'kitchen',Bathroom:'bathroom',DiningRoom:'dining',ChildRoom:'bedroom',
  SecondRoom:'bedroom',GuestRoom:'bedroom',StudyRoom:'study',Balcony:'balcony',Storage:'storage',WalkIn:'storage'};
const COUNT_KIND_BY_ID=Object.fromEntries((ROOM_TYPES.types||[]).map((t)=>[t.id,COUNT_KIND_BY_NAME[t.name]||'']));
export function roomCountLine(fp){
  const cnt={};
  (fp?.rooms||[]).forEach((r)=>{
    const k=COUNT_KIND_BY_ID[r.source_type??r.type];
    if(k)cnt[k]=(cnt[k]||0)+1;
  });
  return COUNT_ABBR.filter(([k])=>cnt[k]).map(([k,a])=>`${a} ${cnt[k]}`).join(' · ')||'—';
}

// Rank of the plan the current unit was generated from; its row carries a muted USED tag.
let usedRank=null;
export function setUsedRank(rank,doc=document){
  usedRank=Number.isFinite(rank)?rank:null;
  doc.querySelectorAll('#results-list .retr').forEach((row,i)=>{
    const tag=row.querySelector('.used');
    if(tag)tag.textContent=(i+1)===usedRank?'used':'';
  });
}

// Card-thumbnail view mode, shared across both result-list renderers below so
// a user's Graph/Plan choice survives a full re-render (new retrieval, boundary
// edit, etc). Defaults to Plan, as in the style mockup; the toggle in the section header switches to the topology graph.
let cardView='plan';

// Paints one result row's 52 px thumbnail (drawn at 200 px, shown at 52 px) in the current cardView mode.
// 'plan' = the retrieved plan drawing, labels off, with the ink graph on top; 'graph' = the ink graph alone.
function drawCardThumb(tctx,r,{drawFP,drawDoorsWindows,drawTopologyGraph},showClipped=true){
  const css=getComputedStyle(document.documentElement);
  tctx.setLineDash([]);
  tctx.fillStyle=css.getPropertyValue('--ds-ground').trim()||'#f4f4f2';
  tctx.fillRect(0,0,200,200);
  if(!r.fp)return;
  const rot=r.rot||0,mirror=r.mirror||false;
  if(cardView==='graph'){
    // graph only, ink style, with a faint outline of the plan
    drawTopologyGraph?.(tctx,r.fp,r.retrieval,200,200,rot,[0,0],mirror,[],null,null,null,{thumb:true,outline:true,showLinks:true});
  }else{
    // plan with the ink graph on top: nodes and straight links, no labels
    const o={thumb:true,showTypeLabel:false};
    drawFP(tctx,r.fp,200,200,false,showClipped,rot,[0,0],mirror,o);
    drawDoorsWindows(tctx,r.fp,200,200,rot,[0,0],mirror,o);
    drawTopologyGraph?.(tctx,r.fp,r.retrieval,200,200,rot,[0,0],mirror,[],null,null,null,{thumb:true,showLinks:true});
  }
}

// The Graph/Plan text toggle in the section header: flips cardView and
// repaints every thumbnail canvas already on the page in place — it does NOT
// rebuild rows, so selection state / fit cache in the caller is untouched.
let liveThumbs=null;   // {cardEntries,drawFns} of the list on the page, repainted when the theme changes
if(typeof MutationObserver!=='undefined'){
  new MutationObserver(()=>{
    if(liveThumbs)liveThumbs.cardEntries.forEach(({r,tctx,showClipped})=>drawCardThumb(tctx,r,liveThumbs.drawFns,showClipped));
  }).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
}
function bindCardViewToggle(cardEntries,drawFns){
  liveThumbs={cardEntries,drawFns};
  const btn=document.getElementById('retr-view-toggle');
  if(!btn)return;
  const label=()=>{btn.textContent=cardView==='graph'?'Graph view':'Plan view';};
  label();
  btn.onclick=(e)=>{
    e.stopPropagation();
    cardView=cardView==='graph'?'plan':'graph';
    label();
    cardEntries.forEach(({r,tctx,showClipped})=>drawCardThumb(tctx,r,drawFns,showClipped));
  };
}

// One retrieved-plan row: thumbnail, "#1  plan id" (+ USED), "dist · checks", room counts; dev adds the metrics line.
function buildResultRow(r,i,{selected,selectResult,drawFns,cardEntries,showClipped}){
  const row=document.createElement('div');
  // .result-card/.selected kept alongside .retr/.sel: the e2e gate scripts (tools/e2e/*.cjs) select rows by them.
  row.className='retr result-card'+(i===selected?' sel selected':'');
  row.onclick=()=>selectResult(i);

  const tc=document.createElement('canvas');
  tc.width=200;tc.height=200;
  const tctx=tc.getContext('2d');
  cardEntries.push({r,tctx,showClipped});
  drawCardThumb(tctx,r,drawFns,showClipped);
  row.appendChild(tc);

  const ret=r.retrieval||{};
  const fmt=(v)=>v==null?'—':v.toFixed(3);
  const name=String(ret.source_id??r.name??'').replace(/\.[a-z]+$/i,'');
  const sum=ret.flags&&ret.flags.summary;
  let checks='';
  let tip='';
  if(sum&&typeof sum.passed==='number'&&typeof sum.total==='number'){
    const ok=sum.passed===sum.total;
    checks=ok?`checks ${sum.passed}/${sum.total}`:`checks <span class="bad">${sum.passed}/${sum.total}</span>`;
    if(!ok){
      const failing=(Array.isArray(ret.flags.checks)?ret.flags.checks:[]).filter((c)=>c&&c.ok===false).map((c)=>c.sensor||c.name||c.id||c.check||c.label||c.kind).filter(Boolean);
      if(failing.length)tip='failing pre-checks: '+failing.join(', ');
    }
  }
  const dist=(r.dist??ret.dist);
  const t2=[dist!=null?`<span>dist ${dist.toFixed(4)}</span>`:'',checks?`<span>${checks}</span>`:''].filter(Boolean).join(' · ');
  const topo=ret.topo;
  const dayfit=topo&&topo.components?topo.components.daylight_fit:null;
  const rot=((ret.rot??0)*180/Math.PI).toFixed(0);
  const t4=`topo ${fmt(topo&&topo.score)} · dayfit ${fmt(dayfit)} · rot ${rot}°${ret.mirror?' ↔':''} · shp ${fmt(ret.shape_dist)} · ent ${fmt(ret.ent_dist)} · rm ${fmt(ret.room_dist)}`;
  const meta=document.createElement('div');
  meta.innerHTML=`<div class="t1"><span>#${i+1}  ${name}</span><span class="used">${(i+1)===usedRank?'used':''}</span></div>`+
    `<div class="t2">${t2}</div><div class="t3">${r.fp?roomCountLine(r.fp).split(' · ').map((x)=>`<span>${x}</span>`).join(' · '):'—'}</div><div class="t4">${t4}</div>`;
  if(tip)meta.querySelector('.t2').title=tip;
  row.appendChild(meta);
  return row;
}

export function renderAdaptedResultsView({plans,listEl,selectResult,drawFP,drawDoorsWindows,drawGraph,drawTopologyGraph,sync3DSceneIfNeeded}){
  const results=createAdaptedResults(plans);
  const fittedCache={};
  const selected=null;
  const displacementArrows=[];
  const drawFns={drawFP,drawDoorsWindows,drawGraph,drawTopologyGraph};

  listEl.innerHTML='';
  if(!results.length){
    listEl.innerHTML='<div id="results-empty">no adapted results</div>';
    return {results,fittedCache,selected,displacementArrows};
  }

  const cardEntries=[];
  bindCardViewToggle(cardEntries,drawFns);
  results.forEach((r,i)=>listEl.appendChild(buildResultRow(r,i,{selected,selectResult,drawFns,cardEntries,showClipped:true})));

  sync3DSceneIfNeeded(true);
  return {results,fittedCache,selected,displacementArrows};
}

export function renderResultsListView({results,selected,listEl,selectResult,drawFP,drawDoorsWindows,drawGraph,drawTopologyGraph}){
  const drawFns={drawFP,drawDoorsWindows,drawGraph,drawTopologyGraph};
  listEl.innerHTML='';
  if(!results.length){
    listEl.innerHTML='<div id="results-empty">run retrieval to see results</div>';
    return;
  }

  const cardEntries=[];
  bindCardViewToggle(cardEntries,drawFns);
  results.forEach((r,i)=>listEl.appendChild(buildResultRow(r,i,{selected,selectResult,drawFns,cardEntries,showClipped:false})));
}

export function selectResultState({currentSelected,nextIndex,fitMode,fittedCache,fetchFitted,highlightCards,updateCursor,render,sync3DSceneIfNeeded}){
  const next=createResultSelectionState(currentSelected,nextIndex);
  highlightCards(next.selected);
  if(fitMode&&next.selected!==null&&!fittedCache[next.selected])fetchFitted(next.selected);
  updateCursor();
  render();
  sync3DSceneIfNeeded(true);
  return next;
}

export function toggleFitModeState({on,selected,fetchFitted,render,sync3DSceneIfNeeded}){
  const next=createFitModeState(on);
  if(!next.fittedCache&&selected!==null)fetchFitted(selected);
  render();
  sync3DSceneIfNeeded(true);
  return next;
}

export async function fetchFittedState({i,results,fittedCache,boundaryInPlanSpace,setStatus,fitPlanLocal,render,fetchImpl=fetch}){
  const r=results[i];
  if(!r||!r.fp)return fittedCache;
  if(fittedCache[i])return fittedCache;

  const bdryInPlan=boundaryInPlanSpace(r);
  setStatus('fitting…','warn');

  const nextCache={...fittedCache};
  try{
    const resp=await fetchImpl('/fit',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({fp:r.fp,boundary:bdryInPlan}),
    });
    if(!resp.ok)throw new Error('server '+resp.status);
    const data=await resp.json();
    if(data.error)throw new Error(data.error);
    nextCache[i]={fp:data.fp,stats:data.stats,method:'server'};
    const s=data.stats||{};
    setStatus(`fit (server): ${s.moved||0} moved, ${s.skipped||0} irregular, ${s.no_fit||0} too large`,'ok');
  }catch(e){
    console.info('Server fit unavailable, using local fitting:',e.message);
    const {fp:fittedFp,stats}=fitPlanLocal(r.fp,bdryInPlan);
    nextCache[i]={fp:fittedFp,stats,method:'local'};
    const s=stats;
    setStatus(`fit (local): ${s.moved||0} moved, ${s.skipped||0} irregular, ${s.no_fit||0} too large`,'ok');
  }
  render();
  return nextCache;
}