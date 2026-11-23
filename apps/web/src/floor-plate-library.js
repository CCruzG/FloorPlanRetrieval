// Floor plate library (2026-11-06) — sidebar section in the Floor plate tab.
// Saves the drawn outline + its context (entrance, edge types, north bearing,
// street frontage, notes) to the repo file through /floor_plates (see
// packages/floor_plate_design/library.py). Canvas units are normalised; the file is
// in metres (canvas frame, y down), converted with METRES_PER_UNIT.
import { METRES_PER_UNIT } from './constants.js';
import { wallGeometryForPlan } from './plan-drawing-adapter.js';
import { createLoadedBoundaryState } from './queryState.js';

const BTN='flex-shrink:0;padding:1px 4px;font-size:9px;font-family:var(--mono);background:transparent;border:1px solid var(--border2);border-radius:3px;color:var(--muted);cursor:pointer;line-height:1.5';
const BTN_ON='flex-shrink:0;padding:1px 5px;font-size:9px;font-family:var(--mono);background:var(--ds-ink);border:1px solid var(--ds-ink);border-radius:0;color:var(--ds-ground);cursor:pointer;line-height:1.5';
const BTN_RED='flex-shrink:0;padding:1px 5px;font-size:9px;font-family:var(--mono);background:var(--ds-magenta);border:1px solid var(--ds-magenta);border-radius:0;color:var(--ds-ink);cursor:pointer;line-height:1.5';
const INP='min-width:0;font-size:10px;font-family:var(--mono);background:var(--bg2);border:1px solid var(--border2);border-radius:3px;color:var(--text);padding:2px 4px';

export function createFloorPlateLibrary({
  doc,
  getState,        // () => {boundary, closed, entrance, edgeTypes, mode, cW, cH}
  applyState,      // applyBoundaryEditorState
  getViewport,     // () => viewport object (mutated in place)
  n2c,             // normalised -> logical canvas px (no viewport)
  setMode,
  render,
  updateEntranceInfo,
  checkReady,
  loadAssembled,   // (assemblerResult) => void: puts the result in floorPlateState
  clearAssembled,  // () => void: drops an assembled result from floorPlateState
  showUnitTab,     // () => void: switches to the Unit tab
  showPlateTab,    // () => void: switches to the Floor plate tab
  setComposedView, // (view|null) => void: puts the composed drawing data in floorPlateState and renders
  showBuilding,    // (building|null) => void: sets the composed building and, when given, shows the 3D tab
  plateHit,        // (logicalX, logicalY) => unit id | null (hit-test on the drawn plate)
  prepareUnitTab,  // () => void: clears generated overlay, cards and sensor panels of the previous unit
  enterSlot,       // (slot) => void: sets requirements, result cards, selection and generated overlay from a slot
  captureSlot,     // () => Promise<{requirements,candidates,chosen,plan,sensors,options}|null>
}) {
  const $=(id)=>doc.getElementById(id);
  let plates=[];
  let loadedId=null;
  let streetEdges=[];
  let visible=false;
  let fetched=false;
  // Plate composition (2026-11-09): the record from POST /compose_plate (app units; see
  // packages/floor_plate_design/compose.py), the units of the last assemble, the unit open in
  // the Unit tab, and the plate outline to restore when the Floor plate tab shows again.
  let composed=null;
  let assembledUnits=[];
  let selectedUnit=null;   // id of the unit selected on the plate (cyan halo); kept across tab switches
  let activeUnit=null;
  let plateStash=null;

  // ── helpers ───────────────────────────────────────────────────────────────
  const northDeg=()=>{
    const v=parseFloat($('fpl-north')?.value);
    return Number.isFinite(v)?v:0;
  };

  function setStatus(msg,isErr=false){
    const el=$('fpl-status');
    if(!el)return;
    el.textContent=msg||'';
    el.style.color=isErr?'var(--red)':'var(--muted)';
  }

  async function api(method,url,body){
    const resp=await fetch(url,{
      method,
      headers:body?{'Content-Type':'application/json'}:undefined,
      body:body?JSON.stringify(body):undefined,
    });
    let json=null;
    try{json=await resp.json();}catch{/* non-JSON body */}
    if(!resp.ok)throw new Error((json&&json.error)||`HTTP ${resp.status}`);
    return json;
  }

  function currentPayload(){
    const { boundary, closed, entrance, edgeTypes }=getState();
    if(!closed||boundary.length<3)throw new Error('close the boundary first');
    const n=boundary.length;
    const anyType=Array.isArray(edgeTypes)&&edgeTypes.slice(0,n).some(Boolean);
    const k=METRES_PER_UNIT;
    return {
      name:($('fpl-name').value||'').trim()||`plate ${plates.length+1}`,
      boundary_m:boundary.map(({x,y})=>[x*k,y*k]),
      main_entrance_m:entrance?[entrance.x*k,entrance.y*k]:null,
      edge_types:anyType?Array.from({length:n},(_,i)=>edgeTypes[i]||null):[],
      north_deg:northDeg(),
      street_edges:streetEdges.filter((e)=>e<n),
      notes:$('fpl-notes').value||'',
    };
  }

  // ── plate size readout, street info, button state ─────────────────────────
  function sync(){
    if(!visible)return;
    const { boundary }=getState();
    let txt='—';
    if(boundary.length>=2){
      const xs=boundary.map((p)=>p.x*METRES_PER_UNIT),ys=boundary.map((p)=>p.y*METRES_PER_UNIT);
      const w=Math.max(...xs)-Math.min(...xs),h=Math.max(...ys)-Math.min(...ys);
      txt=`${w.toFixed(1)} × ${h.toFixed(1)} m`;
    }
    const size=$('fpl-size');
    if(size&&size.textContent!==txt)size.textContent=txt;
    const street=$('fpl-street-info');
    const edges=overlay().streetEdges;
    const stxt=edges.length?`street frontage: edge${edges.length>1?'s':''} ${edges.join(', ')}`:'street frontage: none';
    if(street&&street.textContent!==stxt)street.textContent=stxt;
    const upd=$('fpl-btn-update');
    if(upd){
      upd.disabled=loadedId===null;
      upd.style.opacity=loadedId===null?'0.4':'1';
      upd.title=loadedId===null?'load a plate first':`replace "${loadedId}"`;
    }
  }

  // What the canvas draws in the Floor plate tab (null elsewhere).
  function overlay(){
    const { boundary, closed, mode }=getState();
    const edges=closed?streetEdges.filter((e)=>e<boundary.length):[];
    return {northDeg:northDeg(),streetEdges:edges,streetMode:mode==='streetEdge',selectedUnit};
  }

  // ── street frontage ─────────────────────────────────────────────────────────────
  function toggleStreetMode(){
    const { closed, mode }=getState();
    if(!closed)return;
    setMode(mode==='streetEdge'?'select':'streetEdge');
    $('canvas-hint').textContent=getState().mode==='streetEdge'
      ?'click boundary edges to mark street frontage · click again to clear'
      :'boundary closed · press retrieve';
    syncModeButton();
  }

  function syncModeButton(){
    $('fpl-btn-street')?.classList.toggle('active',getState().mode==='streetEdge');
  }

  function clickStreetEdge(edge){
    streetEdges=streetEdges.includes(edge)
      ?streetEdges.filter((e)=>e!==edge)
      :[...streetEdges,edge].sort((a,b)=>a-b);
    sync();render();
  }

  // ── viewport fit ──────────────────────────────────────────────────────────
  function fitViewport(){
    const { boundary, cW, cH }=getState();
    if(boundary.length<2||!cW||!cH)return;
    const pts=boundary.map(({x,y})=>n2c(x,y));
    const xs=pts.map((p)=>p[0]),ys=pts.map((p)=>p[1]);
    const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
    const bw=Math.max(maxX-minX,1),bh=Math.max(maxY-minY,1);
    const zoom=Math.max(0.15,Math.min(20,Math.min(cW*0.7/bw,cH*0.7/bh)));
    const vp=getViewport();
    vp.zoom=zoom;
    // logical->screen: (l-c/2)*zoom+c/2+pan ; put the bbox centre on the canvas centre
    vp.panX=-((minX+maxX)/2-cW/2)*zoom;
    vp.panY=-((minY+maxY)/2-cH/2)*zoom;
  }

  // ── load / save ───────────────────────────────────────────────────────────
  function loadPlate(p){
    const k=METRES_PER_UNIT;
    applyState(createLoadedBoundaryState({
      vertices:p.boundary_m.map(([x,y])=>({x:x/k,y:y/k})),
      entrance:p.main_entrance_m?{x:p.main_entrance_m[0]/k,y:p.main_entrance_m[1]/k}:null,
      edgeTypes:(p.edge_types||[]).map((t)=>t||undefined),
    }));
    clearAssembled?.();
    resetComposition();
    showAssembleResult('');
    setStep(1,'not run');
    loadedId=p.id;
    streetEdges=Array.isArray(p.street_edges)?p.street_edges.slice():[];
    $('fpl-name').value=p.name;
    $('fpl-notes').value=p.notes||'';
    $('fpl-north').value=String(p.north_deg??0);
    // same follow-up as the unit boundary library's load
    $('entrance-controls').style.display='block';
    $('btn-entrance-mode').classList.remove('active');
    if(getState().entrance){updateEntranceInfo();}
    else{
      $('btn-clear-entrance').style.display='none';
      $('entrance-info').style.display='none';
      $('s-ent').textContent='—';
    }
    $('canvas-hint').textContent='floor plate loaded';
    $('s-bv').textContent=getState().boundary.length;
    $('result-count').textContent='';
    syncModeButton();
    fitViewport();
    checkReady();
    renderList();
    sync();
    render();
    setStatus(`loaded "${p.name}"`);
  }

  async function saveNew(){
    try{
      const made=await api('POST','/floor_plates',currentPayload());
      loadedId=made.id;
      await refresh();
      setStatus(`saved "${made.name}" as ${made.id}`);
    }catch(err){setStatus(err.message,true);}
    sync();
  }

  async function updateLoaded(){
    if(loadedId===null)return;
    try{
      const made=await api('PUT',`/floor_plates/${encodeURIComponent(loadedId)}`,currentPayload());
      await refresh();
      setStatus(`updated "${made.name}" (${made.id})`);
    }catch(err){setStatus(err.message,true);}
    sync();
  }

  async function refresh(){
    const data=await api('GET','/floor_plates');
    plates=data.plates||[];
    fetched=true;
    renderList();
  }

  async function renamePlate(p,name){
    const { id, area_m2, saved, ...fields }=p;
    try{
      await api('PUT',`/floor_plates/${encodeURIComponent(id)}`,{...fields,name});
      await refresh();
      if(loadedId===id)$('fpl-name').value=name;
      setStatus(`renamed to "${name}"`);
    }catch(err){setStatus(err.message,true);renderList();}
  }

  async function deletePlate(p){
    try{
      await api('DELETE',`/floor_plates/${encodeURIComponent(p.id)}`);
      if(loadedId===p.id)loadedId=null;
      await refresh();
      setStatus(`deleted "${p.name}"`);
    }catch(err){setStatus(err.message,true);renderList();}
    sync();
  }

  // ── list (inline rename / delete confirmation, no dialogs) ───────────────
  function mkBtn(label,title,cb,cls){
    const b=doc.createElement('button');
    b.textContent=label;b.title=title;b.style.cssText=BTN;
    if(cls)b.className=cls;
    b.onmouseover=()=>{b.style.borderColor='var(--accent)';b.style.color='var(--accent)';};
    b.onmouseout=()=>{b.style.borderColor='var(--border2)';b.style.color='var(--muted)';};
    b.onclick=cb;
    return b;
  }

  function renderList(){
    const el=$('fpl-list');
    if(!el)return;
    el.innerHTML='';
    if(!plates.length){
      el.innerHTML='<div style="font-size:10px;color:var(--muted)">no saved floor plates</div>';
      return;
    }
    plates.forEach((p)=>{
      const row=doc.createElement('div');
      row.className='fpl-row';
      row.dataset.id=p.id;
      row.style.cssText='display:flex;flex-direction:column;gap:1px';
      const top=doc.createElement('div');
      top.style.cssText='display:flex;align-items:center;gap:3px';
      const lbl=doc.createElement('span');
      lbl.className='fpl-row-name';
      lbl.style.cssText='flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:10px;color:'+(p.id===loadedId?'var(--accent)':'var(--text)');
      lbl.textContent=p.name;
      lbl.title=p.id+' · saved '+(p.saved||'').slice(0,16).replace('T',' ');
      top.appendChild(lbl);
      top.appendChild(mkBtn('load','load this plate',()=>loadPlate(p),'fpl-load'));
      top.appendChild(mkBtn('✎','rename',()=>startRename(row,p),'fpl-rename'));
      top.appendChild(mkBtn('✕','delete',()=>startDelete(row,p),'fpl-delete'));
      const meta=doc.createElement('div');
      meta.className='fpl-row-meta';
      meta.style.cssText='font-size:9px;color:var(--muted)';
      meta.textContent=`${Math.round(p.area_m2)} m² · ${p.boundary_m.length} vertices`;
      row.appendChild(top);
      row.appendChild(meta);
      el.appendChild(row);
    });
  }

  function startRename(row,p){
    row.innerHTML='';
    const line=doc.createElement('div');
    line.style.cssText='display:flex;align-items:center;gap:3px';
    const inp=doc.createElement('input');
    inp.type='text';inp.value=p.name;inp.className='fpl-rename-input';
    inp.style.cssText=INP+';flex:1';
    const ok=doc.createElement('button');ok.textContent='✓';ok.style.cssText=BTN_ON;ok.className='fpl-rename-ok';
    const no=doc.createElement('button');no.textContent='✕';no.style.cssText=BTN;
    const commit=()=>{const n=inp.value.trim();if(n&&n!==p.name)renamePlate(p,n);else renderList();};
    ok.onclick=commit;no.onclick=()=>renderList();
    inp.onkeydown=(e)=>{if(e.key==='Enter')commit();if(e.key==='Escape')renderList();};
    line.appendChild(inp);line.appendChild(ok);line.appendChild(no);
    row.appendChild(line);
    inp.focus();inp.select();
  }

  function startDelete(row,p){
    row.innerHTML='';
    const line=doc.createElement('div');
    line.style.cssText='display:flex;align-items:center;gap:3px';
    const msg=doc.createElement('span');
    msg.style.cssText='flex:1;font-size:9px;color:var(--red);white-space:nowrap;overflow:hidden;text-overflow:ellipsis';
    msg.textContent=`Delete "${p.name}"?`;
    const yes=doc.createElement('button');yes.textContent='Yes';yes.style.cssText=BTN_RED;yes.className='fpl-delete-yes';
    const no=doc.createElement('button');no.textContent='No';no.style.cssText=BTN;
    yes.onclick=()=>deletePlate(p);no.onclick=()=>renderList();
    line.appendChild(msg);line.appendChild(yes);line.appendChild(no);
    row.appendChild(line);
  }

  // ── plate assembler (POST /assemble_floor_plate) ──────────────────────────
  const MIX_TYPES=['1B1b','2B1b','2B2b','3B2b'];
  const MIX_DEFAULT={'1B1b':1,'2B1b':1,'2B2b':1,'3B2b':0};

  // Plate steps (2026-11-20): 1 assemble plate, 2 generate all units, 3 fix placement (all units),
  // 4 generate 3D. Each step has a status line (#fpl-step-status-N). Mix weights sit in a closed
  // details block.
  const STEP_LINE='font-size:9px;color:var(--muted);line-height:1.4;min-height:11px;white-space:pre-wrap';
  const NUM_CSS='flex-shrink:0;width:14px;height:14px;border-radius:50%;background:var(--border2);color:var(--text);font-size:9px;display:flex;align-items:center;justify-content:center';

  function stepNum(n){
    const sp=doc.createElement('span');
    sp.className='fpl-step-num';sp.style.cssText=NUM_CSS;sp.textContent=String(n);
    return sp;
  }
  function stepStatusEl(n){
    const el=doc.createElement('div');
    el.id=`fpl-step-status-${n}`;el.className='fpl-step-status';el.style.cssText=STEP_LINE;
    el.textContent='not run';
    return el;
  }
  // The button gets the number badge on its left; the status line sits under both.
  function stepRow(n,btn){
    const wrap=doc.createElement('div');
    wrap.style.cssText='display:flex;flex-direction:column;gap:1px';
    const line=doc.createElement('div');
    line.style.cssText='display:flex;align-items:center;gap:5px';
    line.appendChild(stepNum(n));
    btn.style.flex='1';btn.style.marginTop='0';
    line.appendChild(btn);
    wrap.appendChild(line);
    wrap.appendChild(stepStatusEl(n));
    return wrap;
  }
  function setStep(n,txt,isErr=false){
    const el=$(`fpl-step-status-${n}`);
    if(!el)return;
    el.textContent=txt;
    el.style.color=isErr?'var(--red)':'var(--muted)';
  }

  function buildAssembleBlock(){
    const sec=$('fpl-section');
    if(!sec||$('fpl-assemble'))return;
    const box=doc.createElement('div');
    box.id='fpl-assemble';
    box.style.cssText='margin-top:6px;padding-top:4px;border-top:1px solid var(--border2)';
    const title=doc.createElement('div');
    title.className='sl';
    title.style.cssText='margin-bottom:4px';
    title.textContent='plate steps';
    box.appendChild(title);
    const det=doc.createElement('details');
    det.id='fpl-mix-details';
    det.style.cssText='margin-bottom:4px';
    const sum=doc.createElement('summary');
    sum.style.cssText='font-size:10px;color:var(--muted);cursor:pointer';
    sum.textContent='mix weights';
    det.appendChild(sum);
    const row=doc.createElement('div');
    row.style.cssText='display:grid;grid-template-columns:repeat(4,1fr);gap:3px;margin-top:3px';
    MIX_TYPES.forEach((t)=>{
      const cell=doc.createElement('label');
      cell.style.cssText='display:flex;flex-direction:column;font-size:9px;color:var(--muted);gap:1px';
      cell.textContent=t;
      const inp=doc.createElement('input');
      inp.type='number';inp.min='0';inp.step='1';inp.value=String(MIX_DEFAULT[t]);
      inp.id=`fpl-mix-${t}`;inp.style.cssText=INP+';width:100%;box-sizing:border-box';
      cell.appendChild(inp);row.appendChild(cell);
    });
    det.appendChild(row);
    box.appendChild(det);
    const btn=doc.createElement('button');
    btn.id='fpl-btn-assemble';btn.className='clear-btn';
    btn.textContent='assemble plate';
    btn.addEventListener('click',assemble);
    box.appendChild(stepRow(1,btn));
    const out=doc.createElement('div');
    out.id='fpl-assemble-result';
    out.style.cssText='font-size:9px;color:var(--muted);margin-top:3px;line-height:1.4;white-space:pre-wrap';
    box.appendChild(out);
    sec.appendChild(box);   // after the saved-plate list: load a plate first, then the steps
  }

  function showAssembleResult(txt,isErr=false){
    const el=$('fpl-assemble-result');
    if(!el)return;
    el.textContent=txt;
    el.style.color=isErr?'var(--red)':'var(--muted)';
    $('fpl-unit-buttons')?.remove();
    $('fpl-compose')?.remove();
  }

  // One button per assembled unit. Click: Unit tab, boundary = unit polygon,
  // entrance = unit.entrance_point, edge types = unit.typed_edges, boundary closed.
  // Retrieval is not run. Unit data is metres, canvas frame, y down.
  function openUnit(u){
    const k=METRES_PER_UNIT;
    const types=[];
    (u.typed_edges||[]).forEach((e)=>{types[e.edge_index]=e.type;});
    if(!plateStash){
      const st=getState();
      plateStash={
        boundary:st.boundary.map(({x,y})=>({x,y})),
        entrance:st.entrance?{x:st.entrance.x,y:st.entrance.y}:null,
        edgeTypes:(st.edgeTypes||[]).slice(),
      };
    }
    showUnitTab?.();
    prepareUnitTab?.();
    applyState(createLoadedBoundaryState({
      vertices:u.polygon.map(([x,y])=>({x:x/k,y:y/k})),
      entrance:u.entrance_point?{x:u.entrance_point[0]/k,y:u.entrance_point[1]/k}:null,
      edgeTypes:types,
    }));
    $('entrance-controls').style.display='block';
    $('btn-entrance-mode').classList.remove('active');
    if(getState().entrance){updateEntranceInfo();}
    $('canvas-hint').textContent=`unit ${u.id} loaded · press retrieve`;
    $('s-bv').textContent=getState().boundary.length;
    $('result-count').textContent='';
    fitViewport();
    checkReady();
    render();
    activeUnit=u.id;
    const fxs=$('unit-fix-status');
    if(fxs)fxs.textContent='';
    const slot=composed?.slots?.[u.id];
    if(slot){
      enterSlot?.(slot);
      $('canvas-hint').textContent=`unit ${u.id} from the plate · pick a rank, generate, then back to plate`;
    }
    syncReturn();
  }

  // ── plate composition: generate all, drill-down return, export ────────────
  const SLOT_DONE=['generated','failed','edited','placed'];

  function resetComposition(){
    composed=null;assembledUnits=[];activeUnit=null;plateStash=null;selectedUnit=null;
    setComposedView?.(null);
    showBuilding?.(null);
    syncReturn();
    syncFixButtons();
  }

  function sensorsRecord(sensors){
    if(!sensors||typeof sensors!=='object')return null;
    const checks=Array.isArray(sensors.checks)?sensors.checks:[];
    return {summary:sensors.summary||{},failing:checks.filter((c)=>c&&!c.ok&&!c.skipped)};
  }

  // Drawing data for the canvas: {unitIdx: {rooms (mm), badge{text,fail}}}, joined to
  // floor_plate.units by id. The record itself stays in this module.
  function viewFromRecord(rec,units){
    if(!rec)return null;
    const k=METRES_PER_UNIT*1000;
    const view={};
    (units||[]).forEach((u,idx)=>{
      const slot=rec.slots?.[u.id];
      if(!slot||!SLOT_DONE.includes(slot.status))return;
      const s=slot.sensors?.summary||{};
      if(slot.status==='failed'||!slot.plan){
        view[idx]={rooms:[],badge:{text:`${u.id} ${u.type} failed`,tag:`${String(u.id).toUpperCase()} ${u.type}`,score:'failed',fail:true}};
        return;
      }
      const rooms=(slot.plan.rooms||[]).map((r)=>({
        id:r.id,type:typeof r.type==='string'?r.type:'',
        polygon:(r.polygon||[]).map(([x,y])=>[x*k,y*k]),
        source_type:r.source_type??r.type,
        label:r.label||(typeof r.type==='string'?r.type:'')||'',
      }));
      const score=(typeof s.passed==='number'&&typeof s.total==='number')?` ${s.passed}/${s.total}`:'';
      let walls=null;
      if(slot.plan.frame){
        try{walls=wallGeometryForPlan(slot.plan);}catch(e){console.warn('wall drawing failed',u.id,e);}
      }
      // Rooms that fail a sensor (base ids: a node id r_2/primary belongs to room r_2).
      const failing=[...new Set((slot.sensors?.failing||[]).flatMap((c)=>c.failing_rooms||c.rooms||[]).map((r)=>String(r).split('/')[0]))];
      view[idx]={rooms,walls,failing,badge:{
        text:`${u.id} ${u.type}${score}${slot.status==='edited'?' edited':''}`,
        tag:`${String(u.id).toUpperCase()} ${u.type}`,
        score:score.trim()?score.trim()+(slot.status==='edited'?' edited':''):'',
        fail:s.gates_pass===false,
      }};
    });
    return view;
  }

  function pushView(){
    setComposedView?.(composed,viewFromRecord);
    syncFixButtons();
  }

  // Per-unit "fix" buttons (Floor plate tab): shown for a unit whose slot holds a plan.
  function syncFixButtons(){
    doc.querySelectorAll('#fpl-unit-buttons .fpl-unit-fix').forEach((b)=>{
      const slot=composed?.slots?.[b.dataset.fix];
      b.style.display=(slot&&slot.plan&&SLOT_DONE.includes(slot.status)&&slot.status!=='failed')?'':'none';
    });
  }

  function readMix(){
    const mix={};
    MIX_TYPES.forEach((t)=>{
      const v=parseFloat($(`fpl-mix-${t}`).value);
      mix[t]=Number.isFinite(v)&&v>0?v:0;
    });
    return mix;
  }

  function setComposeStatus(txt,isErr=false){
    const el=$('fpl-compose-status');
    if(!el)return;
    el.textContent=txt;
    el.style.color=isErr?'var(--red)':'var(--muted)';
  }

  async function composeAll(){
    const btn=$('fpl-btn-compose');
    try{
      if(!assembledUnits.length)throw new Error('assemble the plate first');
      const { boundary }=getState();
      const k=METRES_PER_UNIT;
      const n=boundary.length;
      if(btn)btn.disabled=true;
      setComposeStatus('generating all units…');
      setStep(2,'generating…');
      const res=await api('POST','/compose_plate',{
        boundary_m:boundary.map(({x,y})=>[x*k,y*k]),
        mix:readMix(),
        street_edges:streetEdges.filter((e)=>e<n),
        north_deg:northDeg(),
        main_entrance_m:getState().entrance?[getState().entrance.x*k,getState().entrance.y*k]:null,
        balcony:!!$('fpl-chk-balcony')?.checked,
        options:{realiser:$('fpl-sel-realiser')?.value||'relative'},
      });
      if(res.status!=='ok'||!res.record)throw new Error(`${res.status||'no result'}: ${res.reason||''}`);
      const ids=Object.keys(res.record.slots);
      if(ids.length!==assembledUnits.length||!assembledUnits.every((u)=>ids.includes(u.id))){
        throw new Error('the plate changed since it was assembled: assemble again');
      }
      composed=res.record;
      activeUnit=null;
      showBuilding?.(null);
      pushView();
      const slots=Object.values(composed.slots);
      const failed=slots.filter((x)=>x.status==='failed').map((x)=>x.unit_id);
      const red=slots.filter((x)=>x.status!=='failed'&&x.sensors?.summary?.gates_pass===false).map((x)=>x.unit_id);
      setComposeStatus(
        `${slots.length-failed.length}/${slots.length} units generated`+
        (failed.length?`\nfailed: ${failed.join(', ')}`:'')+
        (red.length?`\nhard sensor fails: ${red.join(', ')}`:''));
      setStep(2,`${slots.length-failed.length}/${slots.length} units generated`+(failed.length?` · failed: ${failed.join(', ')}`:''),failed.length>0);
      setStep(3,'not run');
      setStep(4,'not run');
      const ex=$('fpl-btn-export');
      if(ex)ex.style.display='';
      const bw=$('fpl-build-wrap');
      if(bw)bw.style.display='flex';
      const pw=$('fpl-step-3');
      if(pw)pw.style.display='flex';
    }catch(err){setComposeStatus(err.message,true);setStep(2,err.message,true);}
    finally{if(btn)btn.disabled=false;}
  }

  // "fix placement (all units)": the record goes to /compose_plate/place (rule and search, no
  // model, units in parallel); the returned record replaces the composed one, so the badges, the
  // plate drawing and "build 3D" use the fixed plans. Elapsed seconds show while it runs.
  const fmtS=(x)=>x&&typeof x.passed==='number'?`${x.passed}/${x.total}`:'-';
  // One line per fixed unit: status, sensors before to after, seconds, and what the run started from.
  function unitLine(u){
    const st=u.start;
    const from=st&&st.edit&&st.edit!=='none'?(st.carried===false?' · your edit was not carried':` · from your ${st.edit==='swap'?'swap':'earlier fix'}`):'';
    return `${u.unit_id} ${u.status} ${fmtS(u.sensors_before)} → ${fmtS(u.sensors_after)} · ${u.seconds} s`+from+(u.error?` · ${u.error}`:'');
  }
  // Post the record to /compose_plate/place. ids: unit ids to fix, or null for every unit. The returned
  // record replaces the composed one; `onTick(seconds)` runs twice a second while it waits.
  async function postPlace(ids,onTick){
    const t0=Date.now();
    onTick?.(0);
    const timer=setInterval(()=>onTick?.((Date.now()-t0)/1000),500);
    try{
      const body={record:composed};
      if(ids)body.unit_ids=ids;
      const res=await api('POST','/compose_plate/place',body);
      if(res.status!=='ok'||!res.record)throw new Error(res.error||'no result');
      composed=res.record;
      showBuilding?.(null);
      pushView();
      return {res,seconds:(Date.now()-t0)/1000};
    }finally{clearInterval(timer);}
  }
  async function placeAll(){
    const btn=$('fpl-btn-place');
    try{
      if(!composed)throw new Error('generate all units first');
      if(btn)btn.disabled=true;
      const {res,seconds}=await postPlace(null,(t)=>{
        const msg=`fixing placement… ${t.toFixed(0)} s`;
        setComposeStatus(msg);setStep(3,msg);
      });
      setComposeStatus(`placement fixed in ${seconds.toFixed(1)} s (${res.workers} workers)\n${(res.units||[]).map(unitLine).join('\n')}`);
      setStep(3,`fixed in ${seconds.toFixed(1)} s`);
      setStep(4,'not run (plans changed)');
    }catch(err){setComposeStatus(err.message,true);setStep(3,err.message,true);}
    finally{if(btn)btn.disabled=false;}
  }
  // Per-unit "fix" in the Floor plate tab: the unit's slot as it is now (edits kept when they can be rebuilt).
  async function placeOne(uid,fixBtn){
    try{
      if(!composed)throw new Error('generate all units first');
      if(fixBtn)fixBtn.disabled=true;
      const {res,seconds}=await postPlace([uid],(t)=>{
        const msg=`fixing ${uid}… ${t.toFixed(0)} s`;
        setComposeStatus(msg);setStep(3,msg);
      });
      const row=(res.units||[])[0];
      setComposeStatus(`${uid} fixed in ${seconds.toFixed(1)} s\n${row?unitLine(row):''}`);
      setStep(3,row?unitLine(row):`${uid} fixed`,!!(row&&row.error));
      setStep(4,'not run (plans changed)');
    }catch(err){setComposeStatus(err.message,true);setStep(3,err.message,true);}
    finally{if(fixBtn)fixBtn.disabled=false;}
  }
  // "fix placement" in the Unit tab: write the tab's work into the slot (as "back to plate" does),
  // fix that unit, show the fixed plan in the tab. The sensors before and after and the seconds show
  // under the button.
  async function fixInUnit(){
    const btn=$('btn-fix-placement');
    const st=$('unit-fix-status');
    const uid=activeUnit;
    try{
      if(!uid||!composed?.slots?.[uid])throw new Error('open a unit from the plate first');
      if(btn)btn.disabled=true;
      if(st){st.style.color='var(--muted)';st.textContent='fixing…';}
      const work=await captureSlot?.();
      if(work)writeWork(composed.slots[uid],work);
      const {res,seconds}=await postPlace([uid],(t)=>{if(st)st.textContent=`fixing placement… ${t.toFixed(0)} s`;});
      const row=(res.units||[])[0];
      if(st)st.textContent=row?unitLine(row).replace(/^\S+ /,''):`fixed in ${seconds.toFixed(1)} s`;
      if(row&&row.error&&st)st.style.color='var(--red)';
      const slot=composed.slots[uid];
      if(slot)enterSlot?.(slot);   // the tab shows the fixed plan (and, when not fixed, the plan it had)
      setStep(4,'not run (plans changed)');
    }catch(err){
      if(st){st.style.color='var(--red)';st.textContent=err.message;}
    }finally{if(btn)btn.disabled=false;}
  }

  // "build 3D": storeys, floor-to-floor and maximum height go in the record's options; the
  // massing route returns the building and the 3D tab shows it (ARCHITECTURE.md, "Plate composition").
  async function buildBuilding(){
    const btn=$('fpl-btn-build3d');
    try{
      if(!composed)throw new Error('generate all units first');
      const storeys=parseInt($('fpl-storeys').value,10);
      const f2f=parseFloat($('fpl-f2f').value);
      const maxRaw=($('fpl-maxh').value||'').trim();
      const maxH=maxRaw===''?null:parseFloat(maxRaw);
      if(!Number.isInteger(storeys)||storeys<1)throw new Error('storeys must be a whole number of 1 or more');
      if(!Number.isFinite(f2f)||f2f<=0.25)throw new Error('floor-to-floor must be a number above 0.25');
      if(maxH!==null&&!(Number.isFinite(maxH)&&maxH>0))throw new Error('max height must be a positive number or blank');
      composed.options={...(composed.options||{}),storeys,floor_to_floor_m:f2f,max_height_m:maxH};
      if(btn)btn.disabled=true;
      setComposeStatus('building…');
      setStep(4,'building…');
      const b=await api('POST','/compose_plate/massing',{
        record:composed,storeys,floor_to_floor_m:f2f,max_height_m:maxH,
        main_entrance_m:composed.options.main_entrance_m||null,
      });
      const r=b.report||{};
      setComposeStatus(
        `${b.storeys}/${b.storeys_requested} storeys · ${b.total_height_m} m · ${b.prisms.length} prisms · ${b.windows.length} windows`+
        `\n${r.entrance||''}`+(r.unit_fallbacks?.length?`\nno plan, shown as blocks: ${r.unit_fallbacks.join(', ')}`:''));
      setStep(4,`${b.storeys}/${b.storeys_requested} storeys · ${b.total_height_m} m`);
      showBuilding?.(b);
    }catch(err){setComposeStatus(err.message,true);setStep(4,err.message,true);}
    finally{if(btn)btn.disabled=false;}
  }

  async function exportComposed(){
    try{
      if(!composed)throw new Error('generate all units first');
      const data=await api('POST','/compose_plate/export',{record:composed});
      const blob=new Blob([JSON.stringify(data,null,1)],{type:'application/json'});
      const a=doc.createElement('a');
      a.href=URL.createObjectURL(blob);
      a.download='composed-plate.json';
      doc.body.appendChild(a);a.click();a.remove();
      setTimeout(()=>URL.revokeObjectURL(a.href),2000);
      setComposeStatus('exported composed-plate.json');
    }catch(err){setComposeStatus(err.message,true);}
  }

  // Show or hide the "back to plate" block (Unit tab, while a unit from the plate is open).
  function syncReturn(){
    const box=$('unit-return');
    if(!box)return;
    box.style.display=(activeUnit&&!visible)?'block':'none';
    const lbl=$('unit-return-label');
    if(lbl)lbl.textContent=activeUnit?`unit ${activeUnit} opened from the plate`:'';
  }

  // The unit tab's work written into a slot (status edited).
  function writeWork(slot,work){
    slot.requirements=work.requirements;
    slot.candidates=work.candidates;
    slot.chosen=work.chosen;
    slot.plan=work.plan;
    slot.options=work.options;
    slot.sensors=sensorsRecord(work.sensors);
    slot.status='edited';
    slot.error=null;
  }

  // Write the unit's current selection, generated plan, sensors and options into its slot
  // (status edited), then show the plate. With no generated plan and no selection the slot
  // is left as it was.
  async function backToPlate(){
    const btn=$('btn-back-to-plate');
    const slot=activeUnit?composed?.slots?.[activeUnit]:null;
    try{
      if(btn)btn.disabled=true;
      if(slot){
        const work=await captureSlot?.();
        if(work)writeWork(slot,work);
      }
      activeUnit=null;
      pushView();
      showPlateTab?.();
      syncReturn();
    }catch(err){
      $('canvas-hint').textContent=`back to plate failed: ${err.message}`;
    }finally{if(btn)btn.disabled=false;}
  }

  // Single click on the drawn plate (Floor plate tab, select mode): select the unit under the
  // pointer, or clear the selection on empty plate. Returns true when a unit was hit.
  function clickPlate(lx,ly){
    if(!visible||!assembledUnits.length)return false;
    const id=plateHit?.(lx,ly);
    const u=id?assembledUnits.find((x)=>x.id===id):null;
    const next=u?u.id:null;
    if(next!==selectedUnit){selectedUnit=next;render();}
    return !!u;
  }

  // Double click on the plate: open the unit under the pointer in the Unit tab.
  function dblClickPlate(lx,ly){
    if(!visible||!assembledUnits.length)return false;
    const id=plateHit?.(lx,ly);
    const u=id?assembledUnits.find((x)=>x.id===id):null;
    if(!u)return false;
    selectedUnit=u.id;
    openUnit(u);
    return true;
  }

  // The Floor plate tab shows again: put the plate outline back as the boundary.
  function restorePlate(){
    if(!plateStash)return;
    const st=plateStash;
    plateStash=null;
    prepareUnitTab?.();
    applyState(createLoadedBoundaryState({vertices:st.boundary,entrance:st.entrance,edgeTypes:st.edgeTypes}));
    const vp=getViewport();
    vp.zoom=1;vp.panX=0;vp.panY=0;
    if(getState().entrance)updateEntranceInfo();
    $('canvas-hint').textContent='floor plate loaded';
    $('s-bv').textContent=getState().boundary.length;
    $('result-count').textContent='';
    checkReady();
    render();
  }

  function showUnitButtons(units){
    const out=$('fpl-assemble-result');
    if(!out)return;
    const wrap=doc.createElement('div');
    wrap.id='fpl-unit-buttons';
    wrap.style.cssText='display:flex;flex-direction:column;gap:2px;margin-top:4px';
    units.forEach((u)=>{
      const row=doc.createElement('div');
      row.style.cssText='display:flex;gap:3px;align-items:stretch';
      const b=doc.createElement('button');
      b.className='clear-btn';
      b.style.flex='1';
      b.dataset.unit=u.id;
      b.textContent=`open ${u.id} (${u.type}, ${Math.round(u.area)} m²)`;
      b.addEventListener('click',()=>openUnit(u));
      const fx=doc.createElement('button');
      fx.className='clear-btn fpl-unit-fix';
      fx.style.cssText='display:none;flex:0 0 auto;width:auto;padding:0 8px';
      fx.dataset.fix=u.id;
      fx.textContent='fix';
      fx.title=`fix the placement of ${u.id} only (rule and search, no model); keeps your edits when they can be rebuilt`;
      fx.addEventListener('click',()=>placeOne(u.id,fx));
      row.appendChild(b);row.appendChild(fx);
      wrap.appendChild(row);
    });
    out.after(wrap);
    const box=doc.createElement('div');
    box.id='fpl-compose';
    box.style.cssText='display:flex;flex-direction:column;gap:3px;margin-top:6px';
    const gen=doc.createElement('button');
    gen.id='fpl-btn-compose';gen.className='clear-btn';gen.style.marginTop='0';
    gen.textContent='generate all units';
    gen.addEventListener('click',composeAll);
    const balLbl=doc.createElement('label');
    balLbl.style.cssText='display:flex;gap:4px;align-items:center;font-size:9px;color:var(--muted)';
    const bal=doc.createElement('input');
    bal.id='fpl-chk-balcony';bal.type='checkbox';bal.checked=false;
    balLbl.appendChild(bal);balLbl.appendChild(doc.createTextNode('balconies'));
    const rLbl=doc.createElement('label');
    rLbl.style.cssText='display:flex;gap:4px;align-items:center;font-size:9px;color:var(--muted)';
    rLbl.classList.add('dev-only');
    rLbl.title='relative: procedural realiser. grid: the generator\'s own solve.';
    const rSel=doc.createElement('select');
    rSel.id='fpl-sel-realiser';rSel.style.cssText=INP;
    ['relative','grid'].forEach((v)=>{const o=doc.createElement('option');o.value=v;o.textContent=v;rSel.appendChild(o);});
    rLbl.appendChild(doc.createTextNode('realiser'));rLbl.appendChild(rSel);
    const genRow=doc.createElement('div');
    genRow.style.cssText='display:flex;gap:8px;align-items:center;flex-wrap:wrap';
    genRow.appendChild(balLbl);genRow.appendChild(rLbl);
    const pl=doc.createElement('button');
    pl.id='fpl-btn-place';pl.className='clear-btn';pl.style.cssText='margin-top:0';
    pl.title='rule and search on every unit (no model); units run in parallel';
    pl.textContent='fix placement (all units)';
    pl.addEventListener('click',placeAll);
    const ex=doc.createElement('button');
    ex.id='fpl-btn-export';ex.className='clear-btn dev-only';ex.style.cssText='margin-top:0;display:none';
    ex.textContent='export composed plate';
    ex.addEventListener('click',exportComposed);
    const st=doc.createElement('div');
    st.id='fpl-compose-status';
    st.style.cssText='font-size:9px;color:var(--muted);line-height:1.4;white-space:pre-wrap';
    const bw=doc.createElement('div');
    bw.id='fpl-build-wrap';
    bw.style.cssText='display:none;flex-direction:column;gap:3px';
    const row=doc.createElement('div');
    row.style.cssText='display:flex;gap:4px;align-items:center;font-size:9px;color:var(--muted)';
    const mk=(id,label,val,ph)=>{
      const l=doc.createElement('label');
      l.style.cssText='display:flex;flex-direction:column;gap:1px;flex:1;min-width:0';
      l.textContent=label;
      const i=doc.createElement('input');
      i.id=id;i.type='number';i.step=id==='fpl-storeys'?'1':'0.1';i.value=val;i.placeholder=ph||'';i.style.cssText=INP;
      l.appendChild(i);
      return l;
    };
    row.appendChild(mk('fpl-storeys','storeys','4'));
    row.appendChild(mk('fpl-f2f','floor-to-floor m','3.1'));
    row.appendChild(mk('fpl-maxh','max height m','','off'));
    const b3=doc.createElement('button');
    b3.id='fpl-btn-build3d';b3.className='clear-btn';b3.style.marginTop='0';
    b3.textContent='generate 3D';
    b3.addEventListener('click',buildBuilding);
    const step3=stepRow(3,pl);
    step3.id='fpl-step-3';step3.style.display='none';
    const step4=stepRow(4,b3);
    bw.appendChild(row);bw.appendChild(step4);
    box.appendChild(stepRow(2,gen));box.appendChild(genRow);box.appendChild(step3);box.appendChild(ex);box.appendChild(bw);box.appendChild(st);
    wrap.after(box);
  }

  async function assemble(){
    const btn=$('fpl-btn-assemble');
    try{
      const { boundary, closed }=getState();
      if(!closed||boundary.length<3)throw new Error('close the boundary first');
      const mix=readMix();
      if(!Object.values(mix).some((v)=>v>0))throw new Error('give at least one mix weight above 0');
      const k=METRES_PER_UNIT;
      const n=boundary.length;
      if(btn)btn.disabled=true;
      resetComposition();
      showAssembleResult('assembling…');
      setStep(1,'assembling…');
      const res=await api('POST','/assemble_floor_plate',{
        boundary_m:boundary.map(({x,y})=>[x*k,y*k]),
        mix,
        street_edges:streetEdges.filter((e)=>e<n),
        north_deg:northDeg(),
      });
      const m=res.metrics||{};
      if(res.status!=='ok'){
        showAssembleResult(`${res.status}: ${res.reason||''}\ncandidates ${m.candidates_tried??0}, survived ${m.candidates_survived??0}`,true);
        setStep(1,`${res.status}: ${res.reason||''}`,true);
        return;
      }
      loadAssembled(res);
      assembledUnits=res.units||[];
      if(selectedUnit&&!assembledUnits.some((u)=>u.id===selectedUnit))selectedUnit=null;
      const counts=MIX_TYPES.filter((t)=>(m.achieved_counts||{})[t]).map((t)=>`${m.achieved_counts[t]}×${t}`).join(' ');
      showAssembleResult(
        `status: ok\n${m.units} units: ${counts}\ncommons ${m.commons_pct}% · farthest walk ${m.max_walk_m} m · residual ${m.residual_m2} m²`);
      showUnitButtons(res.units||[]);
      setStep(1,`ok · ${m.units} units: ${counts}`);
    }catch(err){showAssembleResult(err.message,true);setStep(1,err.message,true);}
    finally{if(btn)btn.disabled=false;}
  }

  // ── visibility / lifecycle ────────────────────────────────────────────────
  function setVisible(on){
    visible=on;
    const sec=$('fpl-section');
    if(sec)sec.style.display=on?'block':'none';
    if(!on&&getState().mode==='streetEdge'){setMode('select');syncModeButton();}
    if(on)restorePlate();
    syncReturn();
    if(on){
      if(!fetched)refresh().catch((err)=>setStatus(err.message,true));
      sync();
    }
  }

  // Drawing a new boundary: the old plate's context no longer applies.
  function onBoundaryCleared(){
    streetEdges=[];
    loadedId=null;
    clearAssembled?.();
    resetComposition();
    showAssembleResult('');
    setStep(1,'not run');
    if(visible){renderList();sync();}
  }

  // Unit tab hint (2026-11-20): while a unit from the plate is open and its slot holds a plan,
  // "press retrieve" is wrong (the candidates and the plan are loaded). Rewrite it when set.
  function watchUnitHint(){
    const el=$('canvas-hint');
    const MO=doc.defaultView?.MutationObserver;
    if(!el||!MO)return;
    new MO(()=>{
      if(!activeUnit||visible)return;
      const slot=composed?.slots?.[activeUnit];
      if(!slot||!slot.plan)return;
      if(/press retrieve/.test(el.textContent)){
        el.textContent=`unit ${activeUnit} from the plate · pick a rank, generate, then back to plate`;
      }
    }).observe(el,{childList:true,characterData:true,subtree:true});
  }

  function bind(){
    watchUnitHint();
    $('fpl-btn-street')?.addEventListener('click',toggleStreetMode);
    $('fpl-btn-save-new')?.addEventListener('click',saveNew);
    $('fpl-btn-update')?.addEventListener('click',updateLoaded);
    $('fpl-north')?.addEventListener('input',()=>render());
    $('btn-back-to-plate')?.addEventListener('click',backToPlate);
    $('btn-fix-placement')?.addEventListener('click',fixInUnit);
  }
  buildAssembleBlock();
  bind();

  return { setVisible, sync, overlay, clickStreetEdge, onBoundaryCleared, syncModeButton, clickPlate, dblClickPlate };
}
