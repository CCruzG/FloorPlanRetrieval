// Floor plate library (2026-11-06) — sidebar section in the Floor plate tab.
// Saves the drawn outline + its context (entrance, edge types, north bearing,
// street frontage, notes) to the repo file through /floor_plates (see
// packages/floor_plate_design/library.py). Canvas units are normalised; the file is
// in metres (canvas frame, y down), converted with METRES_PER_UNIT.
import { METRES_PER_UNIT } from './constants.js';
import { wallGeometryForPlan } from './plan-drawing-adapter.js';
import { createLoadedBoundaryState } from './queryState.js';

const BTN='flex-shrink:0;padding:1px 5px;font-size:10px;font-family:var(--mono);background:transparent;border:1px solid var(--border2);border-radius:0;color:var(--muted);cursor:pointer;line-height:1.5';
const BTN_ON='flex-shrink:0;padding:1px 5px;font-size:9px;font-family:var(--mono);background:var(--ds-ink);border:1px solid var(--ds-ink);border-radius:0;color:var(--ds-ground);cursor:pointer;line-height:1.5';
const BTN_RED='flex-shrink:0;padding:1px 5px;font-size:9px;font-family:var(--mono);background:var(--ds-magenta);border:1px solid var(--ds-magenta);border-radius:0;color:var(--ds-ink);cursor:pointer;line-height:1.5';
const INP='min-width:0;font-size:10px;font-family:var(--mono);background:var(--bg2);border:1px solid var(--border2);border-radius:0;color:var(--text);padding:2px 4px';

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
  setPlateBriefs,  // ({unitId: text}|null, {unitId: spare-area text}|null) => void: puts the slot brief text in floorPlateState and renders
  setComposedView, // (view|null) => void: puts the composed drawing data in floorPlateState and renders
  showBuilding,    // (building|null) => void: sets the composed building and, when given, shows the 3D tab
  plateHit,        // (logicalX, logicalY) => unit id | null (hit-test on the drawn plate)
  prepareUnitTab,  // () => void: clears generated overlay, cards and sensor panels of the previous unit
  setUnitBrief,    // (requirements) => void: sets bedrooms, bathrooms and the four brief checkboxes of the Unit tab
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
  let preBriefs={};   // before composition: {unit_id: {type, requirements, brief_notes, brief_suggestion, edited}}
  let assembledUnits=[];
  let lastAssembleBody=null; // body of the last successful /assemble_floor_plate, reused by the brief call
  let selectedUnit=null;   // id of the unit selected on the plate (cyan halo); kept across tab switches
  let activeUnit=null;
  let plateStash=null;

  // ── helpers ───────────────────────────────────────────────────────────────
  const plateName=()=>{
    const p=plates.find((x)=>x.id===loadedId);
    return (p&&p.name)||($('fpl-name')?.value||'').trim();
  };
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
    syncChrome();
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
    const nameEl=$('fpl-plate-name');
    const pn=plateName()||'—';
    if(nameEl&&nameEl.textContent!==pn)nameEl.textContent=pn;
    const areaEl=$('fpl-area');
    if(areaEl){
      let a=0;
      if(boundary.length>=3){
        boundary.forEach((p,i)=>{const q=boundary[(i+1)%boundary.length];a+=p.x*q.y-q.x*p.y;});
        a=Math.abs(a)/2*METRES_PER_UNIT*METRES_PER_UNIT;
      }
      const at=a>0?`${a.toFixed(1)} m²`:'—';
      if(areaEl.textContent!==at)areaEl.textContent=at;
    }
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
      el.innerHTML='<div class="note" style="padding:4px 6px">no saved floor plates</div>';
      return;
    }
    plates.forEach((p)=>{
      const row=doc.createElement('div');
      row.className='fpl-row'+(p.id===loadedId?' cur':'');
      row.dataset.id=p.id;
      const lbl=doc.createElement('span');
      lbl.className='fpl-row-name';
      lbl.textContent=p.name;
      lbl.title=p.id+' · saved '+(p.saved||'').slice(0,16).replace('T',' ')+' · '+p.boundary_m.length+' vertices';
      const meta=doc.createElement('span');
      meta.className='fpl-row-meta';
      meta.textContent=`${Math.round(p.area_m2)} m²`;
      row.appendChild(lbl);
      row.appendChild(meta);
      row.appendChild(mkBtn('load','load this plate',()=>loadPlate(p),'fpl-load'));
      row.appendChild(mkBtn('✎','rename',()=>startRename(row,p),'fpl-rename'));
      row.appendChild(mkBtn('✕','delete',()=>startDelete(row,p),'fpl-delete'));
      el.appendChild(row);
    });
  }

  function startRename(row,p){
    row.innerHTML='';
    const line=doc.createElement('div');
    line.style.cssText='display:flex;align-items:center;gap:3px;flex:1;min-width:0';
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
    line.style.cssText='display:flex;align-items:center;gap:3px;flex:1;min-width:0';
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

  // Plate steps (2026-11-23): 1 assemble, 2 generate all units, 3 fix placement, 4 generate 3D.
  // The step buttons are static markup (index.html); each row shows a short chip (done / next /
  // running / failed / not run). #fpl-step-status-N keeps the full line (dev mode). One primary
  // button clicks the button of the next step; one muted line under the list says what happened.
  const STEP_NAMES={1:'Assemble',2:'Generate all units',3:'Fix placement',4:'Generate 3D'};
  let plateOnly=false;
  fetch('/config').then((r)=>r.json()).then((j)=>{
    plateOnly=!!(j&&j.config&&j.config.plate_only);
    if(plateOnly){render();renderNote();}
  }).catch(()=>{});
  const STEP_BTN={1:'fpl-btn-assemble',2:'fpl-btn-compose',3:'fpl-btn-place',4:'fpl-btn-build3d'};
  const stepState={1:'not run',2:'not run',3:'not run',4:'not run'};
  const notes={a:'',c:'',err:false};

  function classify(txt,isErr){
    if(isErr)return 'failed';
    if(/^not run/.test(txt))return 'not run';
    if(txt.includes('…'))return 'running';
    return 'done';
  }
  function setStep(n,txt,isErr=false){
    const el=$(`fpl-step-status-${n}`);
    if(el){
      el.textContent=txt;
      el.style.color=isErr?'var(--red)':'var(--muted)';
    }
    const was=stepState[n];
    stepState[n]=classify(txt,isErr);
    syncSteps();
    if(was!==stepState[n])render();   // the drawing heading says which step the plate is after
  }
  const firstOpenStep=()=>[1,2,3,4].find((n)=>stepState[n]!=='done');
  function syncSteps(){
    const cur=firstOpenStep()||4;
    const set=(id,fn)=>{const e=$(id);if(e)fn(e);};
    [1,2,3,4].forEach((n)=>{
      const li=doc.querySelector(`#fpl-steps li[data-step="${n}"]`);
      if(li){
        li.classList.toggle('current',n===cur&&stepState[n]!=='done');
        li.classList.toggle('failed',stepState[n]==='failed');
      }
      set(`fpl-chip-${n}`,(e)=>{
        const t=stepState[n]==='not run'?(n===cur?'next':'not run'):stepState[n];
        if(e.textContent!==t)e.textContent=t;
      });
    });
    const dis=(n,v)=>set(STEP_BTN[n],(b)=>{if(b.disabled!==v)b.disabled=v;});
    dis(1,stepState[1]==='running');
    dis(2,plateOnly||!assembledUnits.length||stepState[2]==='running');
    dis(3,plateOnly||!composed||stepState[3]==='running');
    dis(4,plateOnly||!composed||stepState[4]==='running');
    if(plateOnly)[2,3,4].forEach((n)=>set(STEP_BTN[n],(b)=>{if(b.title!=='plate-only mode')b.title='plate-only mode';}));
    set('fpl-build-wrap',(e)=>{const v=composed?'flex':'none';if(e.style.display!==v)e.style.display=v;});
    set('fpl-btn-export',(e)=>{const v=composed?'':'none';if(e.style.display!==v)e.style.display=v;});
    set('fpl-btn-next',(b)=>{
      const label=STEP_NAMES[cur];
      const hint=$('fpl-next-hint');
      b.firstChild.textContent=label;
      const h=(cur===2||cur===3)&&assembledUnits.length?`${assembledUnits.length} units`:'';
      if(hint&&hint.textContent!==h)hint.textContent=h;
      const d=!!$(STEP_BTN[cur])?.disabled;
      if(b.disabled!==d)b.disabled=d;
    });
    set('fpl-btn-assemble-again',(b)=>{const v=stepState[1]==='done'&&cur!==1?'':'none';if(b.style.display!==v)b.style.display=v;});
  }
  function renderNote(){
    const el=$('fpl-steps-note');
    if(!el)return;
    const txt=[plateOnly?'Plate-only mode: units are not generated.':'',notes.a,notes.c].filter(Boolean).join(' · ');
    if(el.textContent!==txt)el.textContent=txt;
    el.classList.toggle('err',!!notes.err&&!!txt);
  }

  function buildAssembleBlock(){
    if(!$('fpl-btn-assemble'))return;
    $('fpl-btn-assemble').addEventListener('click',assemble);
    $('fpl-chk-balcony')?.addEventListener('change',loadBriefs);
    $('fpl-btn-compose').addEventListener('click',composeAll);
    $('fpl-btn-place').addEventListener('click',placeAll);
    $('fpl-btn-build3d').addEventListener('click',buildBuilding);
    $('fpl-btn-export')?.addEventListener('click',exportComposed);
    $('fpl-btn-next')?.addEventListener('click',()=>{$(STEP_BTN[plateOnly?1:(firstOpenStep()||4)])?.click();});
    $('fpl-btn-assemble-again')?.addEventListener('click',()=>$('fpl-btn-assemble')?.click());
    syncSteps();
  }

  function showAssembleResult(txt,isErr=false){
    const el=$('fpl-assemble-result');
    if(el){
      el.textContent=txt;
      el.style.color=isErr?'var(--red)':'var(--muted)';
    }
    const cs=$('fpl-compose-status');
    if(cs)cs.textContent='';
    notes.a=isErr?txt.split('\n').join(' · '):'';
    notes.c='';notes.err=isErr;
    renderNote();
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
    selectedUnit=u.id;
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
    }else{
      // No composition yet: the unit's pre-slot brief sets the controls, never the last unit's state.
      const pb=preBriefs[u.id];
      setUnitBrief?.(pb?pb.requirements:{});
    }
    syncReturn();
    renderAgentRun(null);
    const ags=$('agent-status');if(ags)ags.textContent='';
    refreshAgentBlock();
  }

  // ── plate composition: generate all, drill-down return, export ────────────
  const SLOT_DONE=['generated','failed','edited','placed'];

  function resetComposition(){
    composed=null;assembledUnits=[];activeUnit=null;plateStash=null;selectedUnit=null;preBriefs={};
    setComposedView?.(null);
    setPlateBriefs?.(null);
    lastAssembleBody=null;
    showBuilding?.(null);
    [2,3,4].forEach((n)=>setStep(n,'not run'));
    syncReturn();
    syncFixButtons();
    renderUnits();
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
    pushSlotBriefs();
    syncFixButtons();
  }

  // Per-unit "fix" buttons (Floor plate tab): shown for a unit whose slot holds a plan.
  function syncFixButtons(){
    doc.querySelectorAll('#fpl-unit-buttons .fpl-unit-fix').forEach((b)=>{
      const slot=composed?.slots?.[b.dataset.fix];
      b.style.display=(slot&&slot.plan&&SLOT_DONE.includes(slot.status)&&slot.status!=='failed')?'':'none';
    });
  }

  // rule 1: rows hidden (radio markup kept in index.html); always circulation_first
  const readLayout=()=>'circulation_first';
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
    if(el){
      el.textContent=txt;
      el.style.color=isErr?'var(--red)':'var(--muted)';
    }
    const lines=String(txt||'').split('\n');
    notes.c=lines.slice(0,/units generated/.test(txt||'')?3:1).join(' · ');
    notes.err=!!isErr;
    renderNote();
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
        layout:readLayout(),
        main_entrance_m:getState().entrance?[getState().entrance.x*k,getState().entrance.y*k]:null,
        balcony:!!$('fpl-chk-balcony')?.checked,
        briefs:editedBriefs(),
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
    }catch(err){setComposeStatus(err.message,true);setStep(2,err.message,true);}
    finally{if(btn)btn.disabled=false;syncSteps();}
  }

  // "fix placement (all units)": the record goes to /compose_plate/place (rule and search, no
  // model, units in parallel); the returned record replaces the composed one, so the badges, the
  // plate drawing and "build 3D" use the fixed plans. Elapsed seconds show while it runs.
  const fmtS=(x)=>x&&typeof x.passed==='number'?`${x.passed}/${x.total}`:'-';
  // One line per fixed unit: status, sensors before to after, seconds, and what the run started from.
  function unitLine(u){
    const st=u.start;
    const from=st&&st.edit&&st.edit!=='none'?(st.carried===false?' · your edit was not carried':` · from your ${st.edit==='swap'?'swap':'earlier fix'}`):'';
    return `${u.unit_id} ${u.status}${u.improved?' (improved, kept)':''} ${fmtS(u.sensors_before)} → ${fmtS(u.sensors_after)} · ${u.seconds} s`+from+(u.error?` · ${u.error}`:'');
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
    finally{if(btn)btn.disabled=false;syncSteps();}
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
    finally{if(fixBtn)fixBtn.disabled=false;syncSteps();}
  }
  // ── Agent pass (A4, 2026-11-26) ───────────────────────────────────────────
  // After "fix placement", when a hard check still fails the Unit tab offers "Ask the agent". The agent
  // starts from the plan after the fix and the best state is kept (server: /compose_plate/agent). Recorded
  // runs replay with no model call (the demo fallback); the select lists the recordings for this unit.
  const esc=(x)=>String(x??'').replace(/[&<>"]/g,(c)=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
  function failNames(sum){return (sum?.failing||[]).map((f)=>f.sensor);}
  function checksLine(label,sum,prev){
    if(!sum)return '';
    const names=failNames(sum);
    const failing=names.length?names.map((n)=>`<span class="ag-fail">${esc(n)}</span>`).join(', '):'none';
    return `<div>${esc(label)} ${esc(sum.passed)}/${esc(sum.total)} · failing: ${failing}</div>`;
  }
  function renderAgentRun(run){
    const box=$('agent-run');
    if(!box)return;
    if(!run||!run.turns){box.innerHTML='';return;}
    const fin=run.finish||{};
    const finTurn=(run.turns||[]).filter((t)=>t.tool==='finish').pop();
    const steps=(run.turns||[]).filter((t)=>t.tool!=='finish');
    const li=steps.map((t,i)=>`<li class="${t.accepted?'':'ag-rej'}"><span class="ag-tool">${i+1} ${esc(t.tool)}</span>${t.accepted?'':' <span class="ag-fail">not accepted</span>'}
      <div class="ag-args">${esc(JSON.stringify(t.params||{}))}</div><div class="ag-why">${esc(t.why||'')}</div></li>`).join('');
    const kept=run.kept==='agent'?'kept: the agent state'
      :run.kept==='after_fix'?'kept: the plan after the fix (no agent state was better)':'';
    const margin=Object.entries(run.rooms_under_margin||{}).map(([r,m])=>`${esc(r)} ${Number(m).toFixed(2)} m`).join(', ');
    const refs=(run.refusals||[]).map((r)=>`harness refused a finish (${esc(r.kind)}): ${esc(r.text)}`).join('<br>');
    const st=run.stages||{};
    const timing=[`${run.replayed?'replay of a recorded run (no model call), recorded '+(run.recorded_wall_s??'?')+' s':'wall '+run.wall_s+' s'}`,
      st.start_s!=null&&!run.replayed?`start ${st.start_s} s`:'',st.cli_model_s&&!run.replayed?`CLI ${st.cli_model_s} s`:''].filter(Boolean).join(' · ');
    box.innerHTML=`<div class="ag-head">${esc(run.model||'')} · ${steps.length} step(s) · ${esc(timing)}</div>
      <ol>${li||'<li>no step tried</li>'}</ol>
      <div class="ag-fin"><span class="ag-tool">finish ${esc(fin.status||run.status)}</span>
        <div class="ag-why">${esc(fin.reason||run.reason||'')}</div>
        ${finTurn&&finTurn.why?`<div class="ag-args">${esc(finTurn.why)}</div>`:''}</div>
      <div class="ag-checks">${checksLine('before fix',run.sensors_before_fix)}${checksLine('after fix',run.sensors_after_fix)}${checksLine('after agent',run.final_sensors)}
        <div>${esc(kept)}</div>${margin?`<div class="ag-note">note: rooms under 0.10 m: ${margin}</div>`:''}${refs?`<div class="ag-note">${refs}</div>`:''}</div>`;
  }
  let agentRecs=[];
  async function refreshAgentBlock(){
    const box=$('unit-agent');
    if(!box)return;
    const uid=activeUnit;
    const slot=uid?composed?.slots?.[uid]:null;
    const ok=!!(slot&&slot.plan&&SLOT_DONE.includes(slot.status)&&slot.status!=='failed');
    box.style.display=ok?'block':'none';
    if(!ok)return;
    const hardFail=slot.sensors?.summary?.gates_pass===false;
    $('btn-ask-agent').style.display=hardFail?'block':'none';
    try{
      const r=await api('POST','/compose_plate/agent/recordings',{record:composed,unit_id:uid});
      agentRecs=(r.recordings||[]).filter((x)=>x.match!=='other');
    }catch{agentRecs=[];}
    if(activeUnit!==uid)return;
    const sel=$('agent-recording');
    sel.innerHTML=agentRecs.map((x)=>`<option value="${esc(x.file)}">${esc(x.file.replace(/\.json$/,''))} · ${x.match==='exact'?'this unit':'same plan'} · ${esc(x.status)} · ${esc(x.after_fix)}→${esc(x.final)}/${esc(x.total)}</option>`).join('');
    $('agent-replay-row').style.display=agentRecs.length?'block':'none';
  }
  async function runAgent(mode){
    const uid=activeUnit;
    const st=$('agent-status');
    const askBtn=$('btn-ask-agent'),repBtn=$('btn-agent-replay');
    try{
      if(!uid||!composed?.slots?.[uid])throw new Error('open a unit from the plate first');
      const body={record:composed,unit_id:uid,mode};
      if(mode==='replay'){body.transcript=$('agent-recording').value;if(!body.transcript)throw new Error('no recorded run for this unit');}
      askBtn.disabled=repBtn.disabled=true;
      st.style.color='var(--muted)';
      $('agent-run').innerHTML='';
      const t0=Date.now();
      const tick=()=>{const s=((Date.now()-t0)/1000).toFixed(0);
        st.textContent=mode==='replay'?`replaying… ${s} s`:`agent running… ${s} s (starts from the plan after the fix; no search; model through the Claude Code CLI)`;};
      tick();
      const timer=setInterval(tick,500);
      let res;
      try{res=await api('POST','/compose_plate/agent',body);}finally{clearInterval(timer);}
      const run=res.run||{};
      if(run.status==='model_error'){st.style.color='var(--red)';st.textContent=`model error: ${run.reason}`;return;}
      composed=res.record;
      showBuilding?.(null);
      pushView();
      const slot=composed.slots[uid];
      if(slot)enterSlot?.(slot);
      const fin=run.final_sensors;
      st.textContent=`${run.replayed?'replayed':'agent done'} in ${((Date.now()-t0)/1000).toFixed(1)} s · ${run.kept==='agent'?`state kept: ${fin?.passed}/${fin?.total}`:'plan after the fix kept'}`;
      renderAgentRun(run);
      setStep(4,'not run (plans changed)');
      refreshAgentBlock();
    }catch(err){st.style.color='var(--red)';st.textContent=err.message;}
    finally{askBtn.disabled=repBtn.disabled=false;}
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
      renderAgentRun(null);const ags=$('agent-status');if(ags)ags.textContent='';
      refreshAgentBlock();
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
    finally{if(btn)btn.disabled=false;syncSteps();}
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
    syncUnitInfo();
  }

  // Plate composition rows in the Unit tab (unit, type, status).
  function syncUnitInfo(){
    const u=activeUnit?assembledUnits.find((x)=>x.id===activeUnit):null;
    const slot=activeUnit?composed?.slots?.[activeUnit]:null;
    const put=(id,v)=>{const e=$(id);if(e&&e.textContent!==v)e.textContent=v;};
    put('uc-id',activeUnit||'—');
    put('uc-type',u?u.type:'—');
    put('uc-status',slot?slot.status:'—');
  }

  // Everything the chrome shows that follows the plate or the open unit. Runs on every render.
  function syncChrome(){
    syncUnitInfo();
    renderUnits();
    syncSteps();
  }

  // What the drawing heading and the Edits note need.
  function info(){
    const u=activeUnit?assembledUnits.find((x)=>x.id===activeUnit):null;
    const done=[1,2,3,4].filter((n)=>stepState[n]==='done');
    return {
      plateName:plateName(),
      nUnits:assembledUnits.length,
      lastDone:done.length?done[done.length-1]:0,
      activeUnit,
      activeType:u?u.type:'',
      slotStatus:activeUnit?composed?.slots?.[activeUnit]?.status:undefined,
    };
  }

  // Stage 2 rule 3, gate note after a brief edit. Mirror of compose.apply_brief_edit (brain; the write-back
  // is browser-only, so the rule runs here too). From the note text alone: balcony on turns
  // "balcony off: X" into "balcony on by edit (gate: X)"; balcony off restores it.
  const GATE_OFF='balcony off: ',GATE_ON='balcony on by edit (gate: ';
  function applyBriefEdit(slot){
    const on=!!(slot.requirements&&slot.requirements.balcony);
    slot.brief_notes=(slot.brief_notes||[]).map((n)=>{
      if(on&&n.startsWith(GATE_OFF))return `${GATE_ON}${n.slice(GATE_OFF.length)})`;
      if(!on&&n.startsWith(GATE_ON)&&n.endsWith(')'))return `${GATE_OFF}${n.slice(GATE_ON.length,-1)}`;
      return n;
    });
  }

  // Pre-slot briefs: before "generate all units" a unit has no slot. Its brief (requirements, notes) comes from
  // /compose_plate/brief and lives here. `edited` marks a unit whose flags the user changed in the Unit tab.
  const BRIEF_FLAGS=['balcony','study','storage','dining'];
  function writePreBrief(id){
    const pb=preBriefs[id];
    if(!pb)return;
    const now={};
    BRIEF_FLAGS.forEach((k)=>{const el=$(`chk-${k}`);now[k]=!!el?.checked;});
    if(BRIEF_FLAGS.every((k)=>!!pb.requirements[k]===now[k]))return;
    pb.requirements={...pb.requirements,...now};
    applyBriefEdit(pb);
    pb.edited=true;
    pushPreBriefs();
  }
  // The edited briefs for the /compose_plate body: {unit_id: {balcony, study, storage, dining}}.
  function editedBriefs(){
    const out={};
    Object.entries(preBriefs).forEach(([id,pb])=>{
      if(!pb.edited)return;
      out[id]={};BRIEF_FLAGS.forEach((k)=>{out[id][k]=!!pb.requirements[k];});
    });
    return out;
  }
  function pushPreBriefs(){
    const map={},sug={};
    Object.entries(preBriefs).forEach(([id,pb])=>{
      map[id]=briefText(pb);
      if(pb.brief_suggestion)sug[id]=pb.brief_suggestion.replace(' above target','');
    });
    setPlateBriefs?.(map,sug);
  }

  // The unit tab's work written into a slot (status edited).
  function writeWork(slot,work){
    slot.requirements=work.requirements;
    applyBriefEdit(slot);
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
      }else if(activeUnit&&!composed){
        // No composition: nothing is generated. The four flags go into the unit's pre-slot brief.
        writePreBrief(activeUnit);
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
    if(next!==selectedUnit){selectedUnit=next;renderUnits();render();}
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

  // Right panel, Floor plate tab: one row per assembled unit. Click selects (as a click on the
  // plate does), double click opens, "Open unit" opens the selected one, "fix" fixes that unit.
  let unitsSig='';
  function unitRows(){
    return assembledUnits.map((u)=>{
      const slot=composed?.slots?.[u.id];
      const sm=slot?.sensors?.summary;
      const failing=[...new Set((slot?.sensors?.failing||[]).map((c)=>c&&c.sensor).filter(Boolean))];
      const has=sm&&typeof sm.passed==='number'&&typeof sm.total==='number';
      return {
        id:u.id,type:u.type,
        meta:slot?`${slot.status}${failing.length?' · fails '+failing.join(', '):''}`:`${Math.round(u.area)} m² · not generated`,
        score:slot&&slot.status==='failed'?'failed':(has?`${sm.passed}/${sm.total}`:''),
        bad:slot&&slot.status==='failed'?true:!!(has&&sm.passed<sm.total),
      };
    });
  }
  function renderUnits(){
    const box=$('fpl-unit-buttons');
    if(!box)return;
    const rows=unitRows();
    const sig=JSON.stringify(rows);
    if(sig!==unitsSig){
      unitsSig=sig;
      box.innerHTML='';
      if(!rows.length){
        box.innerHTML='<div class="note" id="fpl-units-empty">Assemble the plate to list its units.</div>';
      }
      rows.forEach((r)=>{
        const u=assembledUnits.find((x)=>x.id===r.id);
        const row=doc.createElement('div');
        row.className='unit-row';row.dataset.id=r.id;
        const main=doc.createElement('button');
        main.type='button';main.className='unit-main';main.dataset.unit=r.id;
        main.title=`${r.id}: click to select, double click to open`;
        const name=doc.createElement('span');
        name.innerHTML=`<span class="id"></span> <span class="mono"></span>`;
        name.children[0].textContent=r.id;name.children[1].textContent=r.type;
        const sc=doc.createElement('span');
        sc.className='score';
        if(r.score){const sp=doc.createElement(r.bad?'span':'i');sp.style.fontStyle='normal';if(r.bad)sp.className='bad';sp.textContent=r.score;sc.appendChild(sp);}
        const meta=doc.createElement('span');
        meta.className='meta';meta.textContent=r.meta;
        main.appendChild(name);main.appendChild(sc);main.appendChild(meta);
        const fx=doc.createElement('button');
        fx.type='button';fx.className='fpl-unit-fix';fx.style.display='none';
        fx.dataset.fix=r.id;fx.textContent='fix';
        fx.title=`fix the placement of ${r.id} only (rule and search, no model); keeps your edits when they can be rebuilt`;
        fx.addEventListener('click',(e)=>{e.stopPropagation();placeOne(r.id,fx);});
        row.addEventListener('click',()=>selectUnit(r.id));
        row.addEventListener('dblclick',()=>{if(u)openUnit(u);});
        row.appendChild(main);row.appendChild(fx);
        box.appendChild(row);
      });
      syncFixButtons();
    }
    box.querySelectorAll('.unit-row').forEach((row)=>row.classList.toggle('sel',row.dataset.id===selectedUnit));
    const ob=$('fpl-btn-open-unit');
    if(ob){const d=!(selectedUnit&&assembledUnits.some((x)=>x.id===selectedUnit));if(ob.disabled!==d)ob.disabled=d;}
  }
  function selectUnit(id){
    if(selectedUnit!==id){selectedUnit=id;renderUnits();render();}
  }
  function openSelected(){
    const u=assembledUnits.find((x)=>x.id===selectedUnit);
    if(u)openUnit(u);
  }

  // Slot briefs (stage 2 rules 2 and 4): POST /compose_plate/brief, no retrieval or generation. The short form
  // per unit is "2B2b · bal" or "2B2b · bal off: 4.0 m deep"; it is drawn under the unit label.
  let briefSeq=0;
  function briefText(b){
    const r=b.requirements||{};
    const note=(b.brief_notes||[])[0];
    const extra=['study','storage','dining'].filter((k)=>r[k]).map((k)=>` · ${k}`).join('');
    return `${b.type} · ${note?note.replace(/^balcony /,'bal '):(r.balcony?'bal':'no bal')}${extra}`;
  }
  // With a composition the badge text comes from each slot's current requirements and notes, so an
  // edited unit shows its edited brief. Without one, loadBriefs sets the plate default.
  function pushSlotBriefs(){
    if(!composed?.slots)return;
    const map={},sug={};
    assembledUnits.forEach((u)=>{
      const s=composed.slots[u.id];
      if(!s)return;
      map[u.id]=briefText({type:u.type,requirements:s.requirements,brief_notes:s.brief_notes});
      if(s.brief_suggestion)sug[u.id]=s.brief_suggestion.replace(' above target','');
    });
    setPlateBriefs?.(map,sug);
  }
  async function loadBriefs(){
    if(!lastAssembleBody)return;
    const seq=++briefSeq;
    try{
      const res=await api('POST','/compose_plate/brief',{...lastAssembleBody,balcony:!!$('fpl-chk-balcony')?.checked});
      if(seq!==briefSeq||res.status!=='ok'||!Array.isArray(res.briefs))return;
      if(composed?.slots){
        // Rule 3: only pending slots follow the plate setting. A generated, placed or edited slot keeps
        // the brief its plan was made from; the new setting applies at the next "generate all units".
        res.briefs.forEach((b)=>{
          const s=composed.slots[b.unit_id];
          if(!s||s.status!=='pending')return;
          s.requirements={...s.requirements,...b.requirements};
          s.brief_notes=b.brief_notes||[];
        });
        pushSlotBriefs();
        return;
      }
      // No composition: the plate setting sets every unit's pre-slot brief, except units the user edited.
      res.briefs.forEach((b)=>{
        if(preBriefs[b.unit_id]?.edited)return;
        preBriefs[b.unit_id]={type:b.type,requirements:b.requirements||{},brief_notes:b.brief_notes||[],brief_suggestion:b.brief_suggestion,edited:false};
      });
      pushPreBriefs();
    }catch(err){console.warn('brief failed',err);}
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
      const asmBody={
        boundary_m:boundary.map(({x,y})=>[x*k,y*k]),
        mix,
        street_edges:streetEdges.filter((e)=>e<n),
        north_deg:northDeg(),
        layout:readLayout(),
      };
      const res=await api('POST','/assemble_floor_plate',asmBody);
      const m=res.metrics||{};
      const mset=(id,v)=>{const e=$(id);if(e)e.textContent=(v===undefined||v===null)?'—':String(v);};
      mset('fpl-m-tried',m.candidates_tried);mset('fpl-m-surv',m.candidates_survived);
      mset('fpl-m-walk',m.max_walk_m!==undefined?`${m.max_walk_m} m`:undefined);
      if(res.status!=='ok'){
        showAssembleResult(`${res.status}: ${res.reason||''}\ncandidates ${m.candidates_tried??0}, survived ${m.candidates_survived??0}`,true);
        setStep(1,`${res.status}: ${res.reason||''}`,true);
        return;
      }
      loadAssembled(res);
      assembledUnits=res.units||[];
      lastAssembleBody=asmBody;
      loadBriefs();
      if(selectedUnit&&!assembledUnits.some((u)=>u.id===selectedUnit))selectedUnit=null;
      const counts=MIX_TYPES.filter((t)=>(m.achieved_counts||{})[t]).map((t)=>`${m.achieved_counts[t]}×${t}`).join(' ');
      showAssembleResult(
        `status: ok\n${m.units} units: ${counts}\ncommons ${m.commons_pct}% · farthest walk ${m.max_walk_m} m · residual ${m.residual_m2} m² · merged ${(res.merged||[]).reduce((a,x)=>a+x.area,0).toFixed(1)} m² · voids ${(res.voids||[]).reduce((a,x)=>a+x.area,0).toFixed(1)} m²`);
      renderUnits();
      notes.a=`${m.units} units: ${counts}`;notes.err=false;renderNote();
      setStep(1,`ok · ${m.units} units: ${counts}`);
    }catch(err){showAssembleResult(err.message,true);setStep(1,err.message,true);}
    finally{if(btn)btn.disabled=false;syncSteps();}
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
    $('btn-ask-agent')?.addEventListener('click',()=>runAgent('cli'));
    $('btn-agent-replay')?.addEventListener('click',()=>runAgent('replay'));
    $('fpl-btn-open-unit')?.addEventListener('click',openSelected);
    $('fpl-name')?.addEventListener('input',()=>{if(visible)sync();render();});
  }
  buildAssembleBlock();
  bind();

  return { setVisible, sync, info, selectUnit, overlay, clickStreetEdge, onBoundaryCleared, syncModeButton, clickPlate, dblClickPlate };
}
