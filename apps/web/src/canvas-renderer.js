import { COMMON_AREA_TYPES, METRES_PER_UNIT, RCOLS, ROOM_TYPES, VR } from './constants.js';
import { bdryCenter, rotatePtAround } from './geometry.js';
import { drawWallGeometry } from './plan-drawing-renderer.js';

// id -> abbr lookup for the debug type label drawn on each room in drawFP.
const ROOM_ABBR = Object.fromEntries((ROOM_TYPES.types || []).map((t) => [t.id, t.abbr]));

// Boundary-edge-type colours, still used by the graph overlay (drawTopologyGraph); the graph restyle is a later task.
const EDGE_TYPE_COLOURS = { external: '#22c55e', shared_wall: '#64748b', facing_corridor: '#eab308' };

// ---- Working-drawing style (design system) ---------------------------------
// Colours come from the CSS tokens at draw time, so the canvas follows light and dark.
let PAL=null;       // palette of the current render pass
let curZoom=1;      // viewport zoom of the current render pass (text stays screen-size)
const PATTERNS=new Map();
const THUMB_GRAPH_SCALE=1.8;   // thumbnail graph drawn this much smaller than the main canvas's screen-px sizes

function cssVar(name){
  try{return getComputedStyle(document.documentElement).getPropertyValue(name).trim();}catch(_e){return '';}
}
function parseColour(str,fallback){
  const s=(str||'').trim();
  let m=/^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(s);
  if(m){
    let h=m[1];
    if(h.length===3)h=h.split('').map((ch)=>ch+ch).join('');
    return [parseInt(h.slice(0,2),16),parseInt(h.slice(2,4),16),parseInt(h.slice(4,6),16)];
  }
  m=/^rgba?\(\s*([\d.]+)[ ,]+([\d.]+)[ ,]+([\d.]+)/i.exec(s);
  if(m)return [+m[1],+m[2],+m[3]];
  return fallback;
}
function readPalette(){
  // The fallbacks apply only when tokens.css did not load.
  const ink=parseColour(cssVar('--ds-ink'),[22,22,22]);
  const ground=parseColour(cssVar('--ds-ground'),[244,244,242]);
  const rgba=(c,a)=>`rgba(${c[0]},${c[1]},${c[2]},${a})`;
  const mono=cssVar('--ds-font-mono')||'"IBM Plex Mono", monospace';
  return {
    ink:rgba(ink,1),ground:rgba(ground,1),
    inkA:(a)=>rgba(ink,a),groundA:(a)=>rgba(ground,a),
    inkRgb:ink,mono,
    magenta:cssVar('--ds-magenta')||'#EC008C',   // a room fails a sensor
    cyan:cssVar('--ds-cyan')||'#00AEEF',         // selection, agent and search changes
    // Hover highlight (the mockup's --hi-fill): yellow mixed into the ground, 55% on light, 30% on dark.
    hiFill:(()=>{
      const y=parseColour(cssVar('--ds-yellow'),[255,242,0]),dark=(ground[0]+ground[1]+ground[2])/3<128,a=dark?0.30:0.55;
      return rgba(y.map((v,i)=>Math.round(v*a+ground[i]*(1-a))),1);
    })(),
    key:ink.join(',')+'|'+ground.join(','),
  };
}
// ---- State bands -------------------------------------------------------------
// Magenta = a room fails a sensor; cyan = selected. Both are a band 1.5 px wide just inside the wall face:
// the room interior (room minus wall poche, mm) is outlined at 3 px and clipped to itself, so 1.5 px shows.
const BAND_PX=1.5;
const INTERIORS=new WeakMap();   // wall geometry -> Map(room id -> interior rings, mm)
function roomInterior(walls,id,polyMm){
  const CL=globalThis.ClipperLib;
  if(!walls||!CL)return [polyMm];
  let m=INTERIORS.get(walls);
  if(!m){m=new Map();INTERIORS.set(walls,m);}
  const key=String(id);
  if(m.has(key))return m.get(key);
  const K=100;
  const path=(poly)=>poly.map(([x,y])=>({X:Math.round(x*K),Y:Math.round(y*K)}));
  const cl=new CL.Clipper();
  cl.AddPaths([path(polyMm)],CL.PolyType.ptSubject,true);
  cl.AddPaths((walls.wallPolygons||[]).map(path),CL.PolyType.ptClip,true);
  const sol=new CL.Paths();
  cl.Execute(CL.ClipType.ctDifference,sol,CL.PolyFillType.pftNonZero,CL.PolyFillType.pftEvenOdd);
  const rings=sol.map((p)=>p.map(({X,Y})=>[X/K,Y/K])).filter((r)=>r.length>=3);
  m.set(key,rings);
  return rings;
}
// Stroke the rings (canvas px) as a band inside them. dashed: cyan over a failing room, so the magenta shows between.
function strokeBand(c,rings,colour,dashed){
  if(!rings||!rings.length)return;
  c.save();
  c.beginPath();
  rings.forEach((ring)=>{ring.forEach(([x,y],i)=>{i?c.lineTo(x,y):c.moveTo(x,y);});c.closePath();});
  c.clip('evenodd');
  c.strokeStyle=colour;c.lineWidth=2*BAND_PX/curZoom;c.lineJoin='miter';
  c.setLineDash(dashed?[3/curZoom,4/curZoom]:[]);
  c.stroke();
  c.restore();
}
// Bands for a set of rooms: failing in magenta, selected in cyan (dashed when the room also fails).
// rooms: [{id, polyMm}]; map: mm -> canvas px.
function drawStateBands(c,rooms,walls,map,failing,selected){
  rooms.forEach(({id,polyMm})=>{
    const base=String(id).split('/')[0];
    const fails=!!failing&&failing.has(base);
    const sel=!!selected&&(selected.has(String(id))||selected.has(base));
    if(!fails&&!sel)return;
    const rings=roomInterior(walls,id,polyMm).map((r)=>r.map(map));
    if(fails)strokeBand(c,rings,PAL.magenta,false);
    if(sel)strokeBand(c,rings,PAL.cyan,fails);
  });
}

// A diagonal hatch as a canvas pattern. The tile is drawn once per colour and spacing.
function hatchPattern(c,spacing,alpha){
  const dpr=window.devicePixelRatio||1;
  const key=`${PAL.key}|${spacing}|${alpha}|${dpr}`;
  let pat=PATTERNS.get(key);
  if(!pat){
    const px=Math.max(1,Math.round(spacing*dpr));
    const tile=document.createElement('canvas');
    tile.width=px;tile.height=px;
    const t=tile.getContext('2d');
    t.strokeStyle=PAL.inkA(alpha);t.lineWidth=Math.max(1,dpr);
    t.beginPath();
    t.moveTo(0,px);t.lineTo(px,0);
    t.moveTo(-px/2,px/2);t.lineTo(px/2,-px/2);
    t.moveTo(px/2,px*1.5);t.lineTo(px*1.5,px/2);
    t.stroke();
    pat=c.createPattern(tile,'repeat');
    PATTERNS.set(key,pat);
  }
  try{pat.setTransform(new DOMMatrix().scale(1/(dpr*curZoom)));}catch(_e){/* older engines: unscaled */}
  return pat;
}
const FILL_HATCH=(c)=>hatchPattern(c,6,0.30);
const FILL_HATCH_DENSE=(c)=>hatchPattern(c,3,0.45);

// Room kinds from the generator's type strings, or from the source type id.
const KIND_BY_TYPE_NAME={LivingRoom:'living',MasterRoom:'master_bedroom',Kitchen:'kitchen',Bathroom:'bathroom',DiningRoom:'dining',
  ChildRoom:'bedroom',SecondRoom:'bedroom',GuestRoom:'bedroom',StudyRoom:'study',Balcony:'balcony',Entrance:'entrance',Storage:'storage',WalkIn:'storage'};
const KIND_BY_ID=Object.fromEntries((ROOM_TYPES.types||[]).map((t)=>[t.id,KIND_BY_TYPE_NAME[t.name]||'']));
const KIND_ABBR={living:'LIV',bedroom:'BED',master_bedroom:'MBED',kitchen:'KIT',bathroom:'BATH',hallway:'HALL',dining:'DIN',study:'STU',balcony:'BAL',storage:'STO',entrance:'ENT'};
function roomKind(room){
  if(String(room?.id??'').includes('/circ'))return 'hallway';
  const raw=String(room?.type??room?.label??'').toLowerCase().replace(/[\s-]+/g,'_');
  if(KIND_ABBR[raw])return raw;
  if(raw==='masterroom'||raw==='master')return 'master_bedroom';
  if(raw==='circulation')return 'hallway';
  if(raw.includes('master'))return 'master_bedroom';
  if(raw.includes('bed')||raw==='child_room'||raw==='second_room'||raw==='guest_room')return 'bedroom';
  if(raw.includes('hall')||raw.includes('circ'))return 'hallway';
  const byId=KIND_BY_ID[room?.source_type];
  return byId||raw;
}
// Fill style for a room kind: hatch for circulation, ink tones for the rest, none for living and dining.
function roomFillStyle(c,kind){
  if(kind==='hallway'||kind==='entrance')return FILL_HATCH(c);
  if(kind==='kitchen'||kind==='bathroom')return PAL.inkA(0.16);
  if(kind==='bedroom'||kind==='master_bedroom'||kind==='study'||kind==='balcony'||kind==='storage')return PAL.inkA(0.07);
  return null;
}
function polyPath(c,pts){
  c.beginPath();
  pts.forEach(([x,y],i)=>{i===0?c.moveTo(x,y):c.lineTo(x,y);});
  c.closePath();
}
function pointInPoly(pt,poly){
  let inside=false;
  for(let i=0,j=poly.length-1;i<poly.length;j=i++){
    const [xi,yi]=poly[i],[xj,yj]=poly[j];
    if((yi>pt[1])!==(yj>pt[1])&&pt[0]<(xj-xi)*(pt[1]-yi)/(yj-yi)+xi)inside=!inside;
  }
  return inside;
}
function segDist(p,a,b){
  const dx=b[0]-a[0],dy=b[1]-a[1];
  const t=Math.max(0,Math.min(1,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy||1)));
  return Math.hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy);
}
// Label anchor: the sampled interior point farthest from the edges. r is that distance.
function labelPoint(poly){
  const xs=poly.map((p)=>p[0]),ys=poly.map((p)=>p[1]);
  const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  let best=null,bd=-1;
  for(let i=1;i<24;i++)for(let j=1;j<24;j++){
    const p=[x0+(x1-x0)*i/24,y0+(y1-y0)*j/24];
    if(!pointInPoly(p,poly))continue;
    let d=Infinity;
    for(let k=0;k<poly.length;k++)d=Math.min(d,segDist(p,poly[k],poly[(k+1)%poly.length]));
    if(d>bd){bd=d;best=p;}
  }
  return {p:best||[(x0+x1)/2,(y0+y1)/2],r:Math.max(bd,0)};
}
// Plex Mono text at screen size under zoom, with a ground halo so it reads over hatch and lines.
function drawLabel(c,text,x,y,{weight=600,size=10.5,fill=null,halo=true,align='center',rotate=0,spacing='0.04em'}={}){
  c.save();
  c.translate(x,y);
  if(rotate)c.rotate(rotate);
  c.font=`${weight} ${size/curZoom}px ${PAL.mono}`;
  c.textAlign=align;c.textBaseline='alphabetic';
  try{c.letterSpacing=spacing;}catch(_e){/* not supported */}
  if(halo){c.lineJoin='round';c.lineWidth=3/curZoom;c.strokeStyle=PAL.ground;c.strokeText(text,0,0);}
  c.fillStyle=fill||PAL.ink;
  c.fillText(text,0,0);
  c.restore();
}
// ---- Room graph overlay (ink only) --------------------------------------------
// Links by connection: open (2) 2.5 px solid; door (1) 1.25 px solid; adjacent with a wall between (0) 0.75 px dotted.
// Every link has a ground halo under it. Widths are screen px (divided by the viewport zoom).
const LINK_STYLE={2:{w:2.5,dash:null},1:{w:1.25,dash:null},0:{w:0.75,dash:[1,3]}};
function graphLine(c,a,b,w,dash){
  const z=curZoom;
  c.save();c.lineJoin='round';
  c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);
  c.setLineDash([]);c.lineCap='round';c.lineWidth=(w+3)/z;c.strokeStyle=PAL.groundA(0.85);c.stroke();
  c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);
  c.lineCap=dash?'round':'butt';c.setLineDash(dash?dash.map((d)=>d/z):[]);c.lineWidth=w/z;c.strokeStyle=PAL.ink;c.stroke();
  c.restore();
}
function linkKind(conn){return conn===2?2:conn===1?1:0;}
// Room-edge contact: 0.5 px dashed line from the node, ending in a 5 px filled ink square.
function drawContact(c,a,b){
  const z=curZoom;
  graphLine(c,a,b,0.5,[3,2]);
  c.save();c.fillStyle=PAL.ink;c.fillRect(b[0]-2.5/z,b[1]-2.5/z,5/z,5/z);c.restore();
}
// Entrance link: door-link style from the door middle to the node, with an ink dot at the door.
function drawEntryLink(c,door,node){
  const z=curZoom;
  graphLine(c,door,node,LINK_STYLE[1].w,null);
  c.save();c.beginPath();c.arc(door[0],door[1],3/z,0,Math.PI*2);
  c.fillStyle=PAL.ink;c.fill();c.lineWidth=1/z;c.strokeStyle=PAL.ground;c.stroke();c.restore();
}
// Node: room = filled ink disc with a ground ring; circulation = hollow, ground fill, ink ring.
// A flagged node gets a magenta ring and a selected node a cyan ring (state colours).
function drawGraphNode(c,p,hollow,{flagged=false,selected=false}={}){
  const z=curZoom;
  c.save();c.setLineDash([]);
  c.beginPath();c.arc(p[0],p[1],5/z,0,Math.PI*2);
  if(hollow){c.fillStyle=PAL.ground;c.fill();c.lineWidth=1.25/z;c.strokeStyle=PAL.ink;c.stroke();}
  else{c.fillStyle=PAL.ink;c.fill();c.lineWidth=1.5/z;c.strokeStyle=PAL.ground;c.stroke();}
  if(flagged){c.beginPath();c.arc(p[0],p[1],8.5/z,0,Math.PI*2);c.lineWidth=2/z;c.strokeStyle=PAL.magenta;c.stroke();}
  if(selected){c.beginPath();c.arc(p[0],p[1],(flagged?11.5:8.5)/z,0,Math.PI*2);c.lineWidth=2/z;c.strokeStyle=PAL.cyan;c.stroke();}
  c.restore();
}
// A dimension label beside a boundary edge, on the outer side, clear of the wall poché (half thickness,
// wallHalfPx) plus 4 screen px. a, b: edge ends in ctx px; outward: unit normal in ctx px.
function drawDimOutside(c,text,a,b,outward,wallHalfPx){
  c.save();
  c.font=`400 ${10/curZoom}px ${PAL.mono}`;
  try{c.letterSpacing='0.04em';}catch(_e){/* not supported */}
  const hw=c.measureText(text).width/2,hh=5/curZoom;
  c.restore();
  const d=wallHalfPx+4/curZoom+Math.abs(outward[0])*hw+Math.abs(outward[1])*hh;
  const x=(a[0]+b[0])/2+outward[0]*d,y=(a[1]+b[1])/2+outward[1]*d;
  drawLabel(c,text,x,y+3.5/curZoom,{weight:400,size:10,fill:PAL.inkA(0.6)});
}
function outwardNormal(a,b,poly,probe){
  const L=Math.hypot(b[0]-a[0],b[1]-a[1])||1;
  let nn=[-(b[1]-a[1])/L,(b[0]-a[0])/L];
  const mid=[(a[0]+b[0])/2,(a[1]+b[1])/2];
  if(pointInPoly([mid[0]+nn[0]*probe,mid[1]+nn[1]*probe],poly))nn=[-nn[0],-nn[1]];
  return nn;
}
// Door symbols from the wall geometry (mm): the leaf open at 90 degrees from a hinge at the jamb
// nearer a wall end, and the quarter-circle swing. The leaf swings into the more private room,
// or into the unit for the entrance. rooms: [{px (polygons in ctx coordinates, as map() returns), kind}].
// Side tests run in ctx coordinates, so the rooms and the walls cannot disagree on scale.
const PRIVACY={bedroom:3,master_bedroom:3,study:3,bathroom:3,kitchen:2,storage:2,balcony:1,living:1,dining:1,hallway:0,entrance:0};
// Sliding door (balcony, 2026-11-24): two panels in the opening, each 55% of the width,
// one fixed and one sliding, offset 30 mm either side of the wall line.
function drawSlidingPanels(c,map,start,u,n,w){
  const pw=w*0.55,off=30;
  c.lineWidth=1.25;
  for(const [t0,side] of [[0,1],[w-pw,-1]]){
    const p0=[start[0]+u[0]*t0+n[0]*off*side,start[1]+u[1]*t0+n[1]*off*side];
    const p1=[p0[0]+u[0]*pw,p0[1]+u[1]*pw];
    const [x0,y0]=map(p0),[x1,y1]=map(p1);
    c.beginPath();c.moveTo(x0,y0);c.lineTo(x1,y1);c.stroke();
  }
}
function drawDoorSymbols(c,geo,map,rooms){
  const kindAt=(pt)=>{const m=map(pt);const r=rooms.find((q)=>pointInPoly(m,q.px));return r?(PRIVACY[r.kind]??1):-1;};
  c.save();
  c.setLineDash([]);c.strokeStyle=PAL.ink;
  const server=Array.isArray(geo.doorSyms);
  window.__doorSource=server?'server':'fallback';
  if(server){
    // The generator's symbols (floorplan_core.doors.door_symbols), already in mm.
    for(const s of geo.doorSyms){
      const hinge=s.hinge,u=s.u,n=s.n,w=s.w;
      if(s.kind==='sliding'){drawSlidingPanels(c,map,hinge,u,n,w);continue;}
      const tip=[hinge[0]+n[0]*w,hinge[1]+n[1]*w],jamb=[hinge[0]+u[0]*w,hinge[1]+u[1]*w];
      const [hx,hy]=map(hinge),[tx,ty]=map(tip),[jx,jy]=map(jamb);
      const r=Math.hypot(jx-hx,jy-hy);
      c.lineWidth=1.25;
      c.beginPath();c.moveTo(hx,hy);c.lineTo(tx,ty);c.stroke();
      const cross=u[0]*n[1]-u[1]*n[0];
      c.lineWidth=0.5;
      c.beginPath();c.arc(hx,hy,r,Math.atan2(jy-hy,jx-hx),Math.atan2(ty-hy,tx-hx),cross<0);c.stroke();
    }
    c.restore();
    return;
  }
  for(const d of geo.doors||[]){
    if(!d.width||!d.edge)continue;
    const a=d.edge.start,b=d.edge.end;
    const L=Math.hypot(b[0]-a[0],b[1]-a[1])||1;
    let u=[(b[0]-a[0])/L,(b[1]-a[1])/L];
    const w=d.width;
    if(d.kind==='sliding'){drawSlidingPanels(c,map,[d.centre[0]-u[0]*w/2,d.centre[1]-u[1]*w/2],u,[-u[1],u[0]],w);continue;}
    // hinge on the jamb nearer a wall end
    const ca=Math.hypot(d.centre[0]-a[0],d.centre[1]-a[1]),cb=Math.hypot(d.centre[0]-b[0],d.centre[1]-b[1]);
    let hinge;
    if(ca<=cb){hinge=[d.centre[0]-u[0]*w/2,d.centre[1]-u[1]*w/2];}
    else{u=[-u[0],-u[1]];hinge=[d.centre[0]-u[0]*w/2,d.centre[1]-u[1]*w/2];}
    let n=[-u[1],u[0]];
    const mid=[d.centre[0],d.centre[1]];
    const sideA=kindAt([mid[0]+n[0]*300,mid[1]+n[1]*300]),sideB=kindAt([mid[0]-n[0]*300,mid[1]-n[1]*300]);
    if(d.kind==='entrance'){if(sideB>=0&&sideA<0)n=[-n[0],-n[1]];}
    else if(sideB>sideA)n=[-n[0],-n[1]];
    const tip=[hinge[0]+n[0]*w,hinge[1]+n[1]*w],jamb=[hinge[0]+u[0]*w,hinge[1]+u[1]*w];
    const [hx,hy]=map(hinge),[tx,ty]=map(tip),[jx,jy]=map(jamb);
    const r=Math.hypot(jx-hx,jy-hy);
    c.lineWidth=1.25;
    c.beginPath();c.moveTo(hx,hy);c.lineTo(tx,ty);c.stroke();
    const cross=u[0]*n[1]-u[1]*n[0];
    c.lineWidth=0.5;
    c.beginPath();c.arc(hx,hy,r,Math.atan2(jy-hy,jx-hx),Math.atan2(ty-hy,tx-hx),cross<0);c.stroke();
  }
  c.restore();
}

export function createCanvasRenderer({
  canvas,
  ctx,
  getState,
  getActiveFPState,
  n2c,
  ghost,
  snapToEdge,
  planToCanvas,
}) {
  function updateCursor(){
    const { dragState, hoveredEntrance, hoveredRoom, measureMode, mode }=getState();
    if(measureMode){
      canvas.style.cursor='crosshair';
    }else if(dragState){
      canvas.style.cursor=dragState.mode==='entrance'||dragState.mode==='move'?'grabbing':(dragState.edgeAxis==='h'?'ns-resize':'ew-resize');
    }else if(hoveredEntrance){
      canvas.style.cursor='grab';
    }else if(hoveredRoom){
      canvas.style.cursor=hoveredRoom.mode==='body'?'grab':(hoveredRoom.edgeAxis==='h'?'ns-resize':'ew-resize');
    }else{
      // crosshair only in draw/measure (measure handled above) — select/entrance/edgeType get the default arrow
      canvas.style.cursor=mode==='draw'?'crosshair':'default';
    }
  }

  // Snap targets for the measure tool, in logical canvas px (the n2c frame, before the viewport
  // transform). kind: 'boundary' | 'room' | 'wall'. Unit tab: boundary, generated rooms, wall
  // poche. Plate tab: plate boundary and, when composed, each unit's rooms and walls.
  function getMeasureTargets(){
    const st=getState();
    const out=[];
    const add=(pts,kind,map)=>{(pts||[]).forEach((p)=>{if(Array.isArray(p)||(p&&typeof p.x==='number')){const q=Array.isArray(p)?map(p):map([p.x,p.y]);out.push({x:q[0],y:q[1],kind});}});};
    if(plateDrawn&&lastPlateT&&st.activeTab==='fp'){
      const fpl=st.floorPlateState?.floor_plate||st.floorPlateState;
      const T=lastPlateT,t=([x,y])=>[x*T.scale+T.xOffset,y*T.scale+T.yOffset];
      add(fpl?.boundary,'boundary',t);
      (fpl?.units||[]).forEach((u,i)=>{
        const cu=fpl.composed?.[i];
        if(!cu?.rooms?.length){add(u.polygon,'boundary',t);return;}
        cu.rooms.forEach((r)=>add(r.polygon,'room',t));
        (cu.walls?.wallPolygons||[]).forEach((poly)=>add(poly,'wall',t));
      });
      return out;
    }
    const idn=([x,y])=>n2c(x,y);
    add(st.boundary,'boundary',idn);
    const MM=METRES_PER_UNIT*1000;
    (st.generatedRooms||[]).forEach((r)=>add(r.polygon,'room',idn));
    (st.generatedWalls?.wallPolygons||[]).forEach((poly)=>add(poly,'wall',([x,y])=>n2c(x/MM,y/MM)));
    return out;
  }

  function drawMeasureOverlay(measureMode,measureA,measureB,measureHover,vpZoom){
    lastMeasureText='';
    if(measureMode&&(measureA||measureHover)){
      const z=vpZoom,px=(v)=>v/z;
      const hov=measureHover;
      // A point taken on the floor plate carries its plate-frame position (pf): it follows the plate on a resize.
      const pc=(q)=>(q.pf&&plateDrawn&&lastPlateT)?[q.pf[0]*lastPlateT.scale+lastPlateT.xOffset,q.pf[1]*lastPlateT.scale+lastPlateT.yOffset]:n2c(q.x,q.y);
      const hp=hov?pc(hov.p):null;
      ctx.save();
      ctx.setLineDash([]);ctx.lineCap='butt';
      if(hov){
        const [rx,ry]=hov.raw?n2c(hov.raw.x,hov.raw.y):hp;
        if(hov.snapped&&!measureB){
          ctx.beginPath();ctx.rect(rx-px(4),ry-px(4),px(8),px(8));
          ctx.strokeStyle=PAL.ink;ctx.lineWidth=px(1);ctx.stroke();
        }
        if(hov.locked&&(Math.abs(rx-hp[0])*z>1||Math.abs(ry-hp[1])*z>1)){
          ctx.beginPath();ctx.moveTo(rx,ry);ctx.lineTo(hp[0],hp[1]);
          ctx.setLineDash([px(3),px(3)]);ctx.strokeStyle=PAL.ink;ctx.lineWidth=px(0.5);ctx.stroke();ctx.setLineDash([]);
        }
      }
      const endN=measureA?(measureB||(hov?hov.p:null)):null;
      const tick=(x,y,dx,dy)=>{   // 10 px long, at 45 degrees to the line (dx,dy: unit vector along it)
        const h=px(5)/Math.SQRT2,tx=dx+dy,ty=dy-dx;
        ctx.beginPath();ctx.moveTo(x-h*tx,y-h*ty);ctx.lineTo(x+h*tx,y+h*ty);
        ctx.strokeStyle=PAL.ink;ctx.lineWidth=px(1.25);ctx.stroke();
      };
      if(measureA&&!endN){
        const [x,y]=pc(measureA);tick(x,y,1,0);
      }else if(measureA&&endN){
        const [ax,ay]=pc(measureA),[bx,by]=pc(endN);
        const L=Math.hypot(bx-ax,by-ay);
        if(L*z>=1){
          const ux=(bx-ax)/L,uy=(by-ay)/L;
          ctx.beginPath();ctx.moveTo(ax,ay);ctx.lineTo(bx,by);
          ctx.strokeStyle=PAL.ink;ctx.lineWidth=px(0.75);ctx.stroke();
          tick(ax,ay,ux,uy);tick(bx,by,ux,uy);
          const lenM=(plateDrawn&&lastPlateScaleM)?L/lastPlateScaleM:Math.hypot(endN.x-measureA.x,endN.y-measureA.y)*METRES_PER_UNIT;
          const text=lenM.toFixed(2)+' m';
          lastMeasureText=text;
          const mx=(ax+bx)/2-uy*px(12),my=(ay+by)/2+ux*px(12);
          ctx.font=`400 ${px(11)}px ${PAL.mono}`;ctx.textAlign='center';ctx.textBaseline='middle';
          const w=ctx.measureText(text).width+px(8),h=px(15);
          ctx.fillStyle=PAL.ground;ctx.fillRect(mx-w/2,my-h/2,w,h);
          ctx.fillStyle=PAL.ink;ctx.fillText(text,mx,my);
        }
      }
      ctx.restore();
    }
  }

  let lastGraphNodes=null;
  let lastPlateT=null;
  let lastPlateScaleM=0;      // plate overlay: logical px per metre (0 when the plate overlay is not drawn)
  let plateDrawn=false;       // true while the last render drew the floor plate overlay
  let lastMeasureText='';     // the length text of the last drawn measure

  function render(){
    const {
      boundary,
      closed,
      entrance,
      entranceMode,
      entranceSnap,
      edgeTypes,
      edgeTypeMode,
      hoveredEdge,
      mouse,
      shiftDown,
      snapFirst,
      results,
      selected,
      fitMode,
      fittedCache,
      showPlanBdry,
      showWindows,
      showDoors,
      showCommonArea,
      selectedRoom,
      graphSelection,
      displacementArrows,
      cW,
      cH,
      params,
      floorPlateState,
      devMode,
      viewport,
      activeTab,
      fitState,
      arapDebugRooms,
      arapDebugLabel,
      arapDebugDoor,
      arapDebugReport,
      generatedRooms,
      generatedNodes,
      generatedGrid,
      generatedEdges,
      generatedRoomEdges,
      generatedWalls,
      generatedFailing,
      generatedHighlight,
      measureMode,
      measureA,
      measureB,
      measureHover,
      fpLibOverlay,
      mode,
    }=getState();

    const vpZoom=viewport?.zoom??1;
    const vpPanX=viewport?.panX??0;
    const vpPanY=viewport?.panY??0;

    lastGraphNodes=null;
    plateDrawn=false;

    PAL=readPalette();
    curZoom=vpZoom;
    ctx.clearRect(0,0,cW,cH);
    ctx.fillStyle=PAL.ground;
    ctx.fillRect(0,0,cW,cH);

    // Apply viewport transform for all world-space drawing
    ctx.save();
    ctx.translate(cW/2+vpPanX,cH/2+vpPanY);
    ctx.scale(vpZoom,vpZoom);
    ctx.translate(-cW/2,-cH/2);

    drawScaleGrid(ctx,cW,cH);

    // Plate overlay only on the Floor plate tab (2026-11-09): elsewhere it hid the
    // unit opened from an assembled plate and its retrieved plan.
    if(activeTab==='fp'&&devMode?.enabled&&devMode?.showFloorPlateOverlay&&floorPlateState){
      renderFloorPlate(ctx,floorPlateState,cW,cH,devMode,fpLibOverlay);
      drawMeasureOverlay(measureMode,measureA,measureB,measureHover,vpZoom);
      ctx.restore();
      drawScaleBar(ctx,cW,cH,vpZoom);
      if(fpLibOverlay)drawNorthArrow(ctx,cW,cH,fpLibOverlay.northDeg);
      return;
    }

    if(activeTab!=='fp')drawEdgeStrips(ctx,boundary,closed,edgeTypes);

    if(selected!==null&&results[selected]?.fp){
      let selRot=results[selected].rot||0;
      const selMirror=results[selected].mirror||false;
      const rawPlan=results[selected].fp;
      const isFitTab=activeTab==='fit';
      // In Fit tab: always show the original (un-fitted) plan; fitted cache is irrelevant here.
      const fp=(fitMode&&!isFitTab&&fittedCache[selected]?.fp)||rawPlan;
      const qc=bdryCenter(boundary.map(({x,y})=>[x,y]));
      const pc=bdryCenter(fp.boundary||[]);
      const selOff=[qc[0]-pc[0],qc[1]-pc[1]];
      // Auto-align: orient the retrieved plan so its OWN entrance snaps to the
      // entrance placed on the drawn boundary. retrieval.rot is only a
      // shape-match angle — it does not put the plan's door on the query's
      // door. Rotate the plan (and its graph) so the plan-centre->entrance
      // direction matches the query-centre->entrance direction, snapped to the
      // nearest 90° so rooms stay axis-aligned. Falls back to retrieval.rot when
      // either entrance is missing. Display-only: r.rot itself is untouched, so
      // the fit/adaptation path (which recomputes its own alignment) is unaffected.
      const rpc=bdryCenter(rawPlan.boundary||[]);
      const pEnt=rawPlan.entrance;
      if(entrance&&Array.isArray(pEnt)&&pEnt.length===4&&rpc){
        let emx=(pEnt[0]+pEnt[2])/2, emy=(pEnt[1]+pEnt[3])/2;
        if(selMirror)emy=2*rpc[1]-emy;   // mirror is applied before rotation in t()
        const pDir=Math.atan2(emy-rpc[1],emx-rpc[0]);
        const qDir=Math.atan2(entrance.y-qc[1],entrance.x-qc[0]);
        const half=Math.PI/2;
        selRot=Math.round((qDir-pDir)/half)*half;
      }
      // Once an ARAP debug overlay (align/rectify/etc.) is showing, the raw
      // retrieved-plan preview underneath it is just visual noise — hide it
      // rather than draw both on top of each other.
      const arapActive=!!(arapDebugRooms&&arapDebugRooms.length);
      // Stage-0 generated geometry is its own target-space overlay (drawn below);
      // while it is up, hide the source-space preview + source graph the same way
      // the ARAP debug overlay does, so the two coordinate frames never overlap.
      const genActive=!!(generatedRooms&&generatedRooms.length);
      const planVisible=!arapActive&&!genActive&&(!isFitTab||(fitState?.showOriginal!==false));
      // params.showPlanGeom (default true) is the master switch for the plan's
      // polygonal layer — rooms, plan boundary, doors, windows, entrance — so it
      // can be dropped to read the topology graph alone. The query boundary
      // overlay and the graph are drawn separately and are unaffected.
      const showPlanGeom=params.showPlanGeom!==false;
      // Topology-graph view: shrink the WHOLE retrieved plan (room fills, doors,
      // and the graph nodes) uniformly into the drawn boundary so every node sits
      // on its room AND lands inside the boundary — one transform for both layers,
      // no drift. Contain-scale is about the query-boundary centre (selOff already
      // aligned the plan centre there). Only in the main graph view; the plain
      // preview and the fit tab stay native size. n2c, drawFP's fit-box and the
      // graph's own t() are the same mapping (pad 0.07), so a canvas-space scale
      // about n2c(qc) contains all three consistently.
      const useTargetGraph=!isFitTab&&!genActive&&(params.showGraph||params.showContacts)
        &&results[selected].retrieval?.room_edges&&boundary.length>=3;
      let containScale=null;
      if(useTargetGraph){
        const dcen=(selRot||selMirror)?bdryCenter(rawPlan.boundary||[]):null;
        const toDisp=([x,y])=>{
          if(selMirror&&dcen)y=2*dcen[1]-y;
          if(selRot&&dcen)[x,y]=rotatePtAround([x,y],selRot,dcen);
          return n2c(x+selOff[0],y+selOff[1]);
        };
        const pp=(rawPlan.boundary||[]).map((p)=>toDisp([p[0],p[1]]));
        const tp=boundary.map((b)=>n2c(b.x,b.y));
        if(pp.length&&tp.length){
          const pxs=pp.map((p)=>p[0]),pys=pp.map((p)=>p[1]);
          const txs=tp.map((p)=>p[0]),tys=tp.map((p)=>p[1]);
          const pw=Math.max(...pxs)-Math.min(...pxs),ph=Math.max(...pys)-Math.min(...pys);
          const bw=Math.max(...txs)-Math.min(...txs),bh=Math.max(...tys)-Math.min(...tys);
          if(pw>1e-6&&ph>1e-6){
            containScale={s:Math.min(bw/pw,bh/ph),pivot:n2c(qc[0],qc[1])};
          }
        }
      }
      if(planVisible&&showPlanGeom){
        if(isFitTab)ctx.globalAlpha=0.45;
        if(containScale){
          ctx.save();
          ctx.translate(containScale.pivot[0],containScale.pivot[1]);
          ctx.scale(containScale.s,containScale.s);
          ctx.translate(-containScale.pivot[0],-containScale.pivot[1]);
        }
        drawFP(ctx,fp,cW,cH,false,results[selected].adapted,selRot,selOff,selMirror,
          {showBdry:showPlanBdry,showCommon:showCommonArea,hiliteRoom:selectedRoom,hoverEdge:true,showTypeLabel:false,lineUnit:1/(vpZoom*(containScale?containScale.s:1))});
        drawDoorsWindows(ctx,fp,cW,cH,selRot,selOff,selMirror,{showWin:showWindows,showIntDoors:showDoors,lineUnit:1/(vpZoom*(containScale?containScale.s:1))});
        if(containScale)ctx.restore();
        if(isFitTab)ctx.globalAlpha=1.0;
      }
      if(!arapActive&&!genActive&&(params.showGraph||(params.showContacts&&!isFitTab)||(isFitTab&&fitState?.showGraph&&!fitState?.mappedGraph))){
        // Prefer the rich topology graph (nodes + adjacency + room->boundary
        // connectors) — same renderer the retrieval cards use. room_edges is
        // keyed to the ORIGINAL retrieved plan's boundary, so draw rawPlan (not
        // the fitted fp). Fall back to the plain adjacency graph when a result
        // has no room_edges (e.g. the fit tab).
        const selRet=results[selected].retrieval;
        if(drawTopologyGraph&&selRet&&selRet.room_edges){
          const entSnapG=entrance&&closed?snapToEdge(entrance.x,entrance.y):null;
          lastGraphNodes=drawTopologyGraph(ctx,rawPlan,selRet,cW,cH,selRot,selOff,selMirror,graphSelection,boundary.map(({x,y})=>[x,y]),n2c,containScale,
            {showLinks:!!params.showGraph,showContacts:!!params.showContacts,entranceEdge:entSnapG?entSnapG.edge:null})||null;
        }
        else
          drawGraph(ctx,fp,cW,cH,selRot,selOff,selMirror);
      }
      // Room labels after the graph, so they sit under the nodes when a graph layer is on.
      if(planVisible&&showPlanGeom)drawFPLabels(ctx,fp,cW,cH,selRot,selOff,selMirror,{nodes:lastGraphNodes?lastGraphNodes.nodes:null,containScale,showCommon:showCommonArea,dev:document.body.classList.contains('dev')});
      if(!arapActive&&!isFitTab&&fitMode&&fittedCache[selected]?.fp)drawFitHighlights(ctx,fp,cW,cH,selRot,selOff,selMirror);
      if(!arapActive&&displacementArrows.length)drawDisplacementArrows(ctx,displacementArrows,fp.boundary||[],selRot,selOff,selMirror);
      if(!isFitTab||(fitState?.showBoundary!==false))drawBoundaryOverlay(isFitTab);
      if(isFitTab&&fitState?.showGraph&&fitState?.mappedGraph)
        drawFitGraph(ctx,fitState.mappedGraph);

      const ent=fp.entrance;
      if(!arapActive&&!genActive&&showPlanGeom&&ent&&ent.length===4){
        const cen=bdryCenter(fp.boundary||[]);
        let [ex1,ey1]=[ent[0],ent[1]];
        let [ex2,ey2]=[ent[2],ent[3]];
        if(selMirror){ey1=2*cen[1]-ey1;ey2=2*cen[1]-ey2;}
        [ex1,ey1]=rotatePtAround([ex1,ey1],selRot,cen);
        [ex2,ey2]=rotatePtAround([ex2,ey2],selRot,cen);
        ex1+=selOff[0];ey1+=selOff[1];ex2+=selOff[0];ey2+=selOff[1];
        const [px1,py1]=n2c(ex1,ey1),[px2,py2]=n2c(ex2,ey2);
        ctx.beginPath();ctx.rect(px1,py1,px2-px1,py2-py1);
        ctx.fillStyle='#88888866';ctx.fill();
        ctx.strokeStyle='#555';ctx.lineWidth=2;ctx.setLineDash([]);ctx.stroke();
      }
    }else if(boundary.length>=3&&closed){
      ctx.beginPath();
      boundary.forEach(({x,y},i)=>{
        const [cx,cy]=n2c(x,y);
        i===0?ctx.moveTo(cx,cy):ctx.lineTo(cx,cy);
      });
      ctx.closePath();
      ctx.fillStyle=PAL.inkA(0.04);
      ctx.fill();
    }

    // ARAP debug overlay (2026-08-11) — draws real-geometry output from an
    // arap_bridge.py step (e.g. similarity_align) via the SAME drawFP used
    // for the normal retrieval preview, not a separate renderer. rot/mirror/
    // offset are 0 because this geometry has already been placed in absolute
    // query-space by the actual pipeline step, not the canvas-time
    // rot/mirror display trick the raw retrieved-plan preview relies on.
    if(arapDebugRooms&&arapDebugRooms.length){
      // drawFP early-returns if fp.boundary is empty (line ~694) — this call
      // never passed one, so it silently no-op'd on every call since this
      // overlay was first built. rot/mirror are 0 so the boundary's actual
      // values don't affect the transform, it just needs to be non-empty;
      // the query boundary is the semantically correct thing to pass anyway.
      drawFP(ctx,{rooms:arapDebugRooms,boundary:boundary.map(({x,y})=>[x,y])},cW,cH,true,false,0,[0,0],false,{showBdry:false});
      if(arapDebugDoor&&arapDebugDoor.length===4){
        // Same coordinate frame as the rooms above (absolute query-space,
        // no rot/mirror/offset) — matches drawFP's own internal transform
        // exactly since it's also called with rot=0/offset=[0,0]/mirror=false.
        const pad=0.07;
        const sc=Math.min(cW,cH)*(1-2*pad);
        const dox=(cW-sc)/2,doy=(cH-sc)/2;
        const [dx1,dy1,dx2,dy2]=arapDebugDoor;
        const px1=dx1*sc+dox,py1=dy1*sc+doy,px2=dx2*sc+dox,py2=dy2*sc+doy;
        ctx.beginPath();
        ctx.rect(Math.min(px1,px2),Math.min(py1,py2),Math.abs(px2-px1),Math.abs(py2-py1));
        ctx.fillStyle='#88888666';ctx.fill();
        ctx.strokeStyle='#555';ctx.lineWidth=2;ctx.setLineDash([]);ctx.stroke();
      }
      if(arapDebugLabel){
        ctx.fillStyle='#1e293b';
        ctx.font='11px monospace';
        ctx.fillText(arapDebugLabel,8,cH-8);
      }
      // Stage 1 (re-solve loop) — draw the arrangement's own judgement over the
      // rooms: under-min rooms flagged red with their area/min tag, and a status
      // HUD making the console report legible where the layout is. Read-only.
      if(arapDebugReport){
        const rep=arapDebugReport;
        const pad=0.07,sc=Math.min(cW,cH)*(1-2*pad),dox=(cW-sc)/2,doy=(cH-sc)/2;
        const toPx=([x,y])=>[x*sc+dox,y*sc+doy];
        const okById={};
        (rep.rooms||[]).forEach((rr)=>{okById[rr.id]=rr;});
        ctx.save();
        (arapDebugRooms||[]).forEach((room)=>{
          const rr=okById[room.id];
          if(!rr||!room.polygon||room.polygon.length<3)return;
          const underMin=!rr.ok;
          const noLight=rr.daylight_ok===false;
          const noAccess=rr.access_ok===false;
          if(!underMin&&!noLight&&!noAccess)return;
          // Every failure (size, daylight, access) is magenta; the tag glyph tells them apart.
          ctx.beginPath();
          room.polygon.forEach((p,i)=>{const[px,py]=toPx(p);i===0?ctx.moveTo(px,py):ctx.lineTo(px,py);});
          ctx.closePath();
          ctx.fillStyle=PAL.magenta;ctx.globalAlpha=0.16;ctx.fill();ctx.globalAlpha=1;
          ctx.strokeStyle=PAL.magenta;ctx.lineWidth=2.5;ctx.setLineDash([]);ctx.stroke();
          const cx=room.polygon.reduce((a,p)=>a+p[0],0)/room.polygon.length;
          const cy=room.polygon.reduce((a,p)=>a+p[1],0)/room.polygon.length;
          const[tx,ty]=toPx([cx,cy]);
          const tags=[];
          if(underMin)tags.push([`▲ ${rr.label} ${rr.area_m2}/${rr.min_area_m2}m²`,PAL.magenta]);
          if(noLight)tags.push([`☼ ${rr.label} no daylight`,PAL.magenta]);
          if(noAccess)tags.push([`↛ ${rr.label} no access`,PAL.magenta]);
          ctx.font='9px monospace';ctx.textAlign='center';
          tags.forEach((tg,ti)=>{
            const top=ty-7+ti*16;
            const w=ctx.measureText(tg[0]).width+8;
            ctx.fillStyle=tg[1];ctx.fillRect(tx-w/2,top,w,14);
            ctx.fillStyle='#fff';ctx.fillText(tg[0],tx,top+10);
          });
        });
        ctx.restore();
        // The summary HUD lives in a DOM overlay anchored to the canvas window
        // (updateCanvasHud in main.js), not painted here — so it stays put under
        // pan/zoom. Only the per-room flags above are drawn on the canvas.
      }
    }

    // ── Stage-0 generated overlay (node-driven solver, /generate) ────────────
    // generatedRooms are ALREADY in target (drawn-boundary) space, drawn with the
    // pad-0.07 fit-box (toPx) — the same mapping as n2c and the boundary overlay —
    // so they land inside the drawn boundary with no source->target display trick.
    // Gate on generatedRooms directly: genActive is scoped to the selected-plan
    // branch above and is not in scope here.
    if(generatedRooms&&generatedRooms.length){
      // Draw directly (not via drawFP, which colours by numeric source_type the
      // retrieved plan may not carry): a distinct translucent colour per room +
      // a dark outline so adjacent rooms are separable, the room label at the
      // centroid, and the node dot on top so "node inside its room" is visible.
      const pad=0.07,sc=Math.min(cW,cH)*(1-2*pad),dox=(cW-sc)/2,doy=(cH-sc)/2;
      const toPx=([x,y])=>[x*sc+dox,y*sc+doy];
      ctx.save();
      // Solver grid UNDER the rooms (report.grid_lines): how step 3 cut the
      // boundary. Dashed slate = cut between node bands (moves with the solve);
      // solid amber = pinned to a boundary vertex (notch-aligned, never moves);
      // hatched = cell outside the boundary (no owner, no area credited).
      // Walls and doors (plan-drawing-renderer, via the adapter): on by default, independent
      // of the graph toggle. The graph layers below draw only when the graph toggle is on.
      const drawnWalls=!!(params.drawWalls!==false&&generatedWalls);
      const showGen=!drawnWalls||params.showGraph;
      const MM_UNIT=METRES_PER_UNIT*1000;
      const G=showGen?generatedGrid:null;   // grid, cores, placement are diagnostics: with walls drawn they follow the graph toggle
      if(G&&Array.isArray(G.xs)&&Array.isArray(G.ys)&&G.xs.length>1&&G.ys.length>1){
        ctx.save();ctx.globalAlpha=0.3;   // faint: context under the rooms, not content
        const gx=G.xs,gy=G.ys,x0=gx[0],x1=gx[gx.length-1],y0=gy[0],y1=gy[gy.length-1];
        (G.cells||[]).forEach(([i,j,own])=>{
          if(own!==null&&own!==undefined)return;
          const[ax,ay]=toPx([gx[i],gy[j]]),[bx,by]=toPx([gx[i+1],gy[j+1]]);
          ctx.fillStyle='rgba(100,116,139,0.16)';ctx.fillRect(ax,ay,bx-ax,by-ay);
          ctx.save();ctx.beginPath();ctx.rect(ax,ay,bx-ax,by-ay);ctx.clip();
          ctx.strokeStyle='rgba(100,116,139,0.35)';ctx.lineWidth=1;ctx.setLineDash([]);
          for(let t=-(by-ay);t<(bx-ax);t+=6){ctx.beginPath();ctx.moveTo(ax+t,by);ctx.lineTo(ax+t+(by-ay),ay);ctx.stroke();}
          ctx.restore();
        });
        const pinX=new Set(G.pinned_x||[]),pinY=new Set(G.pinned_y||[]);
        const line=(p,q,pinned)=>{
          const[ax,ay]=toPx(p),[bx,by]=toPx(q);
          ctx.beginPath();ctx.moveTo(ax,ay);ctx.lineTo(bx,by);
          ctx.strokeStyle=pinned?PAL.inkA(0.85):PAL.inkA(0.4);
          ctx.lineWidth=pinned?1.5:1;ctx.setLineDash(pinned?[]:[4,3]);ctx.stroke();
        };
        gx.forEach((x,k)=>line([x,y0],[x,y1],pinX.has(k)));
        gy.forEach((y,k)=>line([x0,y],[x1,y],pinY.has(k)));
        ctx.setLineDash([]);
        ctx.restore();
      }
      // Working-drawing style: tones by room group under the walls; the walls give the edges.
      const genRoomsPx=(generatedRooms||[]).filter((r)=>r.polygon&&r.polygon.length>=3)
        .map((room)=>({room,kind:roomKind(room),px:room.polygon.map(toPx)}));
      genRoomsPx.forEach(({kind,px})=>{
        const fillS=roomFillStyle(ctx,kind);
        if(fillS){polyPath(ctx,px);ctx.fillStyle=fillS;ctx.fill();}
      });
      // Hover highlight: the failing rooms of the sensor row under the pointer, inside the wall face.
      if(generatedHighlight&&generatedHighlight.size){
        const mapMmH=([x,y])=>toPx([x/MM_UNIT,y/MM_UNIT]);
        genRoomsPx.forEach(({room})=>{
          if(!generatedHighlight.has(String(room.id).split('/')[0]))return;
          const polyMm=room.polygon.map(([x,y])=>[x*MM_UNIT,y*MM_UNIT]);
          const rings=roomInterior(drawnWalls?generatedWalls:null,room.id,polyMm).map((r)=>r.map(mapMmH));
          ctx.save();ctx.beginPath();
          rings.forEach((ring)=>{ring.forEach(([x,y],i)=>{i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.closePath();});
          ctx.fillStyle=PAL.hiFill;ctx.fill('evenodd');ctx.restore();
        });
      }
      // Without walls (draw walls off) an outline separates the rooms.
      if(!drawnWalls)genRoomsPx.forEach(({px})=>{polyPath(ctx,px);ctx.strokeStyle=PAL.ink;ctx.lineWidth=1;ctx.setLineDash([]);ctx.stroke();});
      const mapMm=([x,y])=>toPx([x/MM_UNIT,y/MM_UNIT]);
      drawStateBands(ctx,genRoomsPx.map(({room})=>({id:room.id,polyMm:room.polygon.map(([x,y])=>[x*MM_UNIT,y*MM_UNIT])})),
        drawnWalls?generatedWalls:null,mapMm,generatedFailing,new Set((graphSelection||[]).map(String)));
      if(drawnWalls){
        drawWallGeometry(ctx,generatedWalls,mapMm,PAL.ink,null,PAL.ink,0.75);
        drawDoorSymbols(ctx,generatedWalls,mapMm,genRoomsPx.map(({kind,px})=>({px,kind})));
      }
      // Core blocks over the rooms (report.grid_lines.cores): the rectangle of each
      // room's cells that step 3 holds to min_edge. Green dashed = at least
      // min_edge on both sides and still whole after clip + arms; red = short or
      // cut. Label = core size in m against min_edge. Drawn whether or not the
      // core constraint is on, so the toggle shows what the bbox solve leaves.
      const cores=G&&G.cores?G.cores:null;
      if(cores){
        ctx.save();
        Object.values(cores).forEach((cb)=>{
          if(!cb||!cb.rect)return;
          const[ax,ay]=toPx([cb.rect[0],cb.rect[1]]),[bx,by]=toPx([cb.rect[2],cb.rect[3]]);
          const good=cb.meets&&cb.intact;
          ctx.strokeStyle=good?PAL.ink:PAL.magenta;
          ctx.fillStyle=good?PAL.inkA(0.05):PAL.magenta;ctx.globalAlpha=good?1:0.10;
          ctx.lineWidth=2;ctx.setLineDash([6,3]);
          const x=Math.min(ax,bx),y=Math.min(ay,by),w=Math.abs(bx-ax),h=Math.abs(by-ay);
          ctx.fillRect(x+2,y+2,w-4,h-4);ctx.globalAlpha=1;ctx.strokeRect(x+2,y+2,w-4,h-4);
          if(cb.w_mm!=null&&cb.h_mm!=null){
            const txt=`${(cb.w_mm/1000).toFixed(2)}×${(cb.h_mm/1000).toFixed(2)} / ${(cb.min_edge_mm/1000).toFixed(1)}${cb.intact?'':' cut'}${(cb.relaxed||[]).length?' relaxed '+cb.relaxed.join(''):''}`;
            ctx.font='9px monospace';ctx.textAlign='left';
            ctx.fillStyle=good?PAL.ink:PAL.magenta;
            ctx.fillText(txt,x+5,y+12);
          }
        });
        ctx.setLineDash([]);
        ctx.restore();
      }
      // Step-0 placement (spike): an arrow from each node's retrieved position to
      // where its placed core moved it — how far placement departs from retrieval.
      const PL=G&&G.placement&&G.placement.rooms;
      if(PL){
        ctx.save();ctx.strokeStyle=PAL.cyan;ctx.fillStyle=PAL.cyan;ctx.lineWidth=1.5;
        Object.values(PL).forEach((v)=>{
          if(!v||!v.from||!v.to||(v.moved_m||0)<0.05)return;
          const[ax,ay]=toPx(v.from),[bx,by]=toPx(v.to);
          ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(ax,ay);ctx.lineTo(bx,by);ctx.stroke();ctx.setLineDash([]);
          ctx.beginPath();ctx.arc(ax,ay,3,0,Math.PI*2);ctx.stroke();
          const t=Math.atan2(by-ay,bx-ax);
          ctx.beginPath();ctx.moveTo(bx,by);ctx.lineTo(bx-7*Math.cos(t-0.4),by-7*Math.sin(t-0.4));ctx.lineTo(bx-7*Math.cos(t+0.4),by-7*Math.sin(t+0.4));ctx.closePath();ctx.fill();
        });
        ctx.restore();
      }
      // Room graph overlay (ink only): contacts, then links by connection, the entrance link, then nodes.
      // Graph layer = links and the entrance link; Contacts layer = room-edge contacts; nodes show when either is on.
      const layerLinks=!!params.showGraph,layerContacts=!!params.showContacts,layerAny=layerLinks||layerContacts;
      const genEdges=generatedEdges||(results[selected]?.fp?.edges)||[];
      const nodePx={};
      Object.entries(generatedNodes||{}).forEach(([id,p])=>{if(Array.isArray(p)&&p.length>=2)nodePx[String(id)]=toPx(p);});
      // Entrance: the door middle on the drawn boundary, and the room it opens into (nearest room with a node).
      let entryDoor=null,entryRoomId=null,entryEdge=-1;
      if(entrance&&closed){
        const snap=snapToEdge(entrance.x,entrance.y);
        if(snap){
          entryDoor=toPx([snap.px,snap.py]);entryEdge=snap.edge;
          let bd=Infinity;
          genRoomsPx.forEach(({room,px})=>{
            if(!nodePx[String(room.id)])return;
            let d=Infinity;
            for(let k=0;k<px.length;k++)d=Math.min(d,segDist(entryDoor,px[k],px[(k+1)%px.length]));
            if(d<bd){bd=d;entryRoomId=String(room.id);}
          });
        }
      }
      if(layerContacts){
        Object.entries(generatedRoomEdges||{}).forEach(([rid,conns])=>{
          const node=nodePx[String(rid)];
          if(!node)return;
          (Array.isArray(conns)?conns:[]).forEach((cn)=>{
            if(!Array.isArray(cn?.target_point)||cn.target_point.length<2)return;
            const ei=cn.edge_index??cn.target_edge_index;
            if(String(rid)===entryRoomId&&ei===entryEdge)return;   // the entrance link replaces it
            drawContact(ctx,node,toPx(cn.target_point));
          });
        });
      }
      if(layerLinks){
        [0,1,2].forEach((kind)=>genEdges.forEach((e)=>{
          if(linkKind(e.connection)!==kind)return;
          const a=nodePx[String(e.u)],b=nodePx[String(e.v)];
          if(!a||!b)return;
          graphLine(ctx,a,b,LINK_STYLE[kind].w,LINK_STYLE[kind].dash);
        }));
        if(entryDoor&&entryRoomId)drawEntryLink(ctx,entryDoor,nodePx[entryRoomId]);
      }
      const selIds=new Set((graphSelection||[]).map(String));
      if(layerAny)Object.entries(nodePx).forEach(([id,p])=>{
        const base=id.split('/')[0];
        drawGraphNode(ctx,p,id.includes('/circ'),{flagged:!!generatedFailing&&generatedFailing.has(base),selected:selIds.has(id)||selIds.has(base)});
      });
      // F2 (2026-11-24): the generated plan's nodes are the click targets for room selection
      // (swap), in the same frame as the retrieved graph's (pad 0.07, same as n2c).
      if(layerAny)lastGraphNodes={nodes:nodePx,nr:5/curZoom};
      // Labels: abbreviation and area (m2, muted). With a graph layer on, each label sits just below its node;
      // otherwise at the point farthest from the walls. Drawn after the graph, with a ground halo.
      genRoomsPx.forEach(({room,kind,px})=>{
        const lp=labelPoint(px);
        if(lp.r*vpZoom<14)return;
        const node=layerAny?nodePx[String(room.id)]:null;
        const [lx,ly]=node?[node[0],node[1]+21/vpZoom]:lp.p;
        const abbr=KIND_ABBR[kind]||String(room.type??room.id).slice(0,4).toUpperCase();
        const area=polygonArea(room.polygon)*METRES_PER_UNIT*METRES_PER_UNIT;
        drawLabel(ctx,abbr,lx,ly-4/vpZoom);
        drawLabel(ctx,`${area.toFixed(1)} m²`,lx,ly+10/vpZoom,{weight:400,fill:PAL.inkA(0.6)});
      });
      ctx.restore();
      drawLabel(ctx,'stage 0 · generated from nodes',8,cH-8,{weight:400,size:10,fill:PAL.inkA(0.6),halo:false,align:'left'});
    }

    if(!closed&&boundary.length>=1){
      const g=ghost();
      const gx=g?g.x:mouse.x;
      const gy=g?g.y:mouse.y;
      ctx.save();
      ctx.setLineDash([2,4]);
      ctx.lineWidth=0.75;
      boundary.forEach(({x,y})=>{
        const [vx,vy]=n2c(x,y);
        const nearH=g&&Math.abs(gy-y)<0.004;
        ctx.strokeStyle=nearH?PAL.inkA(0.85):PAL.inkA(0.25);
        ctx.beginPath();ctx.moveTo(-99999,vy);ctx.lineTo(99999,vy);ctx.stroke();
        const nearV=g&&Math.abs(gx-x)<0.004;
        ctx.strokeStyle=nearV?PAL.inkA(0.85):PAL.inkA(0.25);
        ctx.beginPath();ctx.moveTo(vx,-99999);ctx.lineTo(vx,99999);ctx.stroke();
      });
      ctx.restore();
    }

    const g=ghost();
    if(g&&boundary.length>0&&!closed){
      const last=boundary[boundary.length-1];
      const [lx,ly]=n2c(last.x,last.y),[gx,gy]=n2c(g.x,g.y);
      ctx.beginPath();ctx.moveTo(lx,ly);ctx.lineTo(gx,gy);
      ctx.strokeStyle=snapFirst?PAL.ink:PAL.inkA(0.55);
      ctx.lineWidth=1.25;ctx.setLineDash([5,4]);ctx.stroke();ctx.setLineDash([]);
      if(!snapFirst){
        ctx.fillStyle=shiftDown?PAL.ink:PAL.inkA(0.55);ctx.fillRect(gx-3,gy-3,6,6);
      }
      const lenM=Math.hypot(g.x-last.x,g.y-last.y)*METRES_PER_UNIT;
      if(lenM>0.05){
        const mx=(lx+gx)/2,my=(ly+gy)/2-8;
        drawLabel(ctx,lenM.toFixed(1)+' m',mx,my,{weight:400,size:10,fill:PAL.inkA(0.6)});
      }
    }

    if(boundary.length>=2){
      // The edge type is shown by the strip and tag outside the wall (drawEdgeStrips), not by line colour.
      // Walls give the edge once drawn; this line carries the boundary before that and while editing.
      const typed=closed&&Array.isArray(edgeTypes)&&edgeTypes.some(Boolean);
      const edgeEdit=closed&&(edgeTypeMode||typed);
      if(closed&&edgeEdit){
        const n=boundary.length;
        for(let i=0;i<n;i++){
          const a=boundary[i],b=boundary[(i+1)%n];
          const [ax,ay]=n2c(a.x,a.y),[bx,by]=n2c(b.x,b.y);
          const t=(edgeTypes&&edgeTypes[i])||null;
          ctx.beginPath();ctx.moveTo(ax,ay);ctx.lineTo(bx,by);
          ctx.strokeStyle=PAL.ink;
          ctx.lineWidth=(hoveredEdge===i)?4:1.25;
          ctx.setLineDash(t?[]:(edgeTypeMode?[4,3]:[]));
          ctx.stroke();
        }
        ctx.setLineDash([]);
      }else{
        ctx.beginPath();
        boundary.forEach(({x,y},i)=>{
          const [cx,cy]=n2c(x,y);
          i===0?ctx.moveTo(cx,cy):ctx.lineTo(cx,cy);
        });
        if(closed)ctx.closePath();
        ctx.strokeStyle=PAL.ink;ctx.lineWidth=1.25;ctx.setLineDash([]);ctx.stroke();
      }

      if(closed){
        const n=boundary.length;
        for(let i=0;i<n;i++){
          const a=boundary[i],b=boundary[(i+1)%n];
          const lenM=Math.hypot(b.x-a.x,b.y-a.y)*METRES_PER_UNIT;
          if(lenM<0.1)continue;
          const [ax,ay]=n2c(a.x,a.y),[bx,by]=n2c(b.x,b.y);
          const pxPoly=boundary.map(({x,y})=>n2c(x,y));
          const nn=outwardNormal([ax,ay],[bx,by],pxPoly,2);
          const pxPerM=(n2c(1,0)[0]-n2c(0,0)[0])/METRES_PER_UNIT;
          // wall half thickness 0.1 m; beyond a typed strip (0.6 m) the label clears the hatch too
          const strip=(edgeTypes&&(edgeTypes[i]==='facing_corridor'||edgeTypes[i]==='shared_wall'))?STRIP_M:0;
          drawDimOutside(ctx,lenM.toFixed(1)+' m',[ax,ay],[bx,by],nn,(0.1+strip)*pxPerM);
        }
      }
    }

    // Vertex handles: hollow squares, the first one filled. Drawn only while the boundary is edited (draw mode) or open.
    if(mode==='draw'||!closed)boundary.forEach(({x,y},i)=>{
      const [cx,cy]=n2c(x,y);
      if(i===0&&snapFirst&&!closed){
        ctx.strokeStyle=PAL.ink;ctx.lineWidth=1.25;ctx.setLineDash([]);
        ctx.strokeRect(cx-8,cy-8,16,16);
      }
      ctx.beginPath();ctx.rect(cx-3,cy-3,6,6);
      ctx.fillStyle=i===0?PAL.ink:PAL.ground;ctx.fill();
      ctx.strokeStyle=PAL.ink;ctx.lineWidth=1.25;ctx.setLineDash([]);ctx.stroke();
    });

    const drawEnt=entrance||(entranceMode&&entranceSnap?{x:entranceSnap.px,y:entranceSnap.py}:null);
    if(drawEnt){
      const snap=entranceMode&&entranceSnap&&!entrance?entranceSnap:snapToEdge(drawEnt.x,drawEnt.y);
      if(snap){
        const [ex,ey]=n2c(snap.px,snap.py);
        const isPreview=!entrance;
        // Arrow outside the wall, pointing in; norm is the outward normal.
        const inx=-snap.normX,iny=-snap.normY;
        const mPx=n2c(1,0)[0]-n2c(0,0)[0]; // px per normalised unit
        const mm=mPx/METRES_PER_UNIT;       // px per metre
        const tip=[ex-inx*0.3*mm,ey-iny*0.3*mm],tail=[ex-inx*1.3*mm,ey-iny*1.3*mm];
        const ah=9,aw=5,px=-iny,py=inx;
        ctx.save();ctx.globalAlpha=isPreview?0.55:1;
        ctx.strokeStyle=PAL.ink;ctx.fillStyle=PAL.ink;ctx.lineWidth=1.25;ctx.setLineDash([]);
        ctx.beginPath();ctx.moveTo(tail[0],tail[1]);ctx.lineTo(tip[0]-inx*ah,tip[1]-iny*ah);ctx.stroke();
        ctx.beginPath();ctx.moveTo(tip[0],tip[1]);
        ctx.lineTo(tip[0]-inx*ah+px*aw,tip[1]-iny*ah+py*aw);
        ctx.lineTo(tip[0]-inx*ah-px*aw,tip[1]-iny*ah-py*aw);ctx.closePath();ctx.fill();
        // Label past the tail; beside the shaft when that would leave the visible canvas.
        const toScreen=([wx,wy])=>[(wx-cW/2)*vpZoom+cW/2+vpPanX,(wy-cH/2)*vpZoom+cH/2+vpPanY];
        let lx,ly,la='center';
        if(Math.abs(inx)>Math.abs(iny)){lx=tail[0]-Math.sign(inx)*6/vpZoom;ly=tail[1]+4/vpZoom;la=inx>0?'right':'left';}
        else{lx=ex-inx*1.75*mm;ly=ey-iny*1.75*mm+4/vpZoom;}
        const [sx,sy]=toScreen([lx,ly]);
        const wS=(66)/1; // label width on screen, about 8 chars at 10.5 px
        const left=la==='right'?sx-wS:la==='left'?sx:sx-wS/2,right=left+wS;
        if(sy>cH-8||sy<12||left<4||right>cW-4){
          const shaft=[(tail[0]+tip[0])/2,(tail[1]+tip[1])/2];
          lx=shaft[0]+(Math.abs(inx)>Math.abs(iny)?0:10/vpZoom);ly=shaft[1]+(Math.abs(inx)>Math.abs(iny)?-8/vpZoom:4/vpZoom);
          la=Math.abs(inx)>Math.abs(iny)?'center':'left';
          const [sx2]=toScreen([lx,ly]);
          if(sx2+wS>cW-4)la='right',lx=shaft[0]-10/vpZoom;
        }
        drawLabel(ctx,'ENTRANCE',lx,ly,{align:la});
        // Entrance handle: hollow square on the wall, only while the entrance is placed or moved.
        if(mode==='entrance'){
          ctx.beginPath();ctx.rect(ex-3,ey-3,6,6);
          ctx.fillStyle=PAL.ground;ctx.fill();ctx.strokeStyle=PAL.ink;ctx.lineWidth=1.25;ctx.stroke();
        }
        ctx.restore();
      }
    }

    // Measure tool overlay: a dimension in drawing convention. Ink only; line weights, ticks and
    // text stay screen-size under zoom (divided by vpZoom). Points are normalised; the plate tab
    // converts the length with the plate's px-per-metre.
    drawMeasureOverlay(measureMode,measureA,measureB,measureHover,vpZoom);

    // Floor plate library: street frontage (world space, thick) and its hover preview.
    if(fpLibOverlay&&closed&&boundary.length>=3){
      const edgeLine=(i,width,colour,dash)=>{
        const a=boundary[i],b=boundary[(i+1)%boundary.length];
        const [ax,ay]=n2c(a.x,a.y),[bx,by]=n2c(b.x,b.y);
        ctx.save();
        ctx.beginPath();ctx.moveTo(ax,ay);ctx.lineTo(bx,by);
        ctx.strokeStyle=colour;ctx.lineWidth=width/vpZoom;ctx.setLineDash(dash);ctx.lineCap='butt';ctx.stroke();
        ctx.restore();
        return [(ax+bx)/2,(ay+by)/2,bx-ax,by-ay];
      };
      if(fpLibOverlay.streetMode&&hoveredEdge!==null&&!fpLibOverlay.streetEdges.includes(hoveredEdge)){
        edgeLine(hoveredEdge,4,PAL.inkA(0.35),[8/vpZoom,5/vpZoom]); // street frontage is a plate property, not a selection: ink, not cyan
      }
      for(const streetEdge of fpLibOverlay.streetEdges){
        const [mx,my,ex,ey]=edgeLine(streetEdge,4,PAL.ink,[10/vpZoom,6/vpZoom]);
        const eL=Math.hypot(ex,ey)||1;
        // outward-ish label offset: away from the plate centroid
        const cxm=boundary.reduce((t,p)=>t+n2c(p.x,p.y)[0],0)/boundary.length;
        const cym=boundary.reduce((t,p)=>t+n2c(p.x,p.y)[1],0)/boundary.length;
        let nx=-ey/eL,ny=ex/eL;
        if(nx*(mx-cxm)+ny*(my-cym)<0){nx=-nx;ny=-ny;}
        // STREET sits beyond the edge-length dimension (drawDimOutside), so the two never overlap:
        // wall half + gap + the dimension's extent along the normal, then a gap and STREET's own half-extent.
        ctx.save();
        const a=boundary[streetEdge],b=boundary[(streetEdge+1)%boundary.length];
        const lenTxt=(Math.hypot(b.x-a.x,b.y-a.y)*METRES_PER_UNIT).toFixed(1)+' m';
        const pxPerM=(n2c(1,0)[0]-n2c(0,0)[0])/METRES_PER_UNIT;
        ctx.font=`400 ${10/vpZoom}px ${PAL.mono}`;
        const dimHw=ctx.measureText(lenTxt).width/2,dimHh=5/vpZoom;
        ctx.font=`600 ${10.5/vpZoom}px ${PAL.mono}`;
        const stHw=ctx.measureText('STREET').width/2,stHh=5.5/vpZoom;
        const ext=(hw,hh)=>Math.abs(nx)*hw+Math.abs(ny)*hh;
        const d=0.1*pxPerM+4/vpZoom+2*ext(dimHw,dimHh)+6/vpZoom+ext(stHw,stHh);
        ctx.fillStyle=PAL.ink;ctx.textAlign='center';ctx.textBaseline='middle';
        ctx.fillText('STREET',mx+nx*d,my+ny*d);
        ctx.restore();
      }
    }

    // Restore ctx from viewport transform, then draw screen-space overlays
    ctx.restore();
    drawScaleBar(ctx,cW,cH,vpZoom);
    if(fpLibOverlay)drawNorthArrow(ctx,cW,cH,fpLibOverlay.northDeg);
  }

  // Edge-property strips outside the unit (Unit tab): a light hatch beyond a facing_corridor edge,
  // a denser one beyond a shared_wall edge, nothing beyond an external edge; a tag on each edge type.
  const EDGE_TAG={external:'EXTERNAL',facing_corridor:'CORRIDOR',shared_wall:'SHARED'};
  const STRIP_M=0.6;
  function drawEdgeStrips(c,boundary,closed,edgeTypes){
    if(!closed||boundary.length<3||!Array.isArray(edgeTypes)||!edgeTypes.some(Boolean))return;
    const poly=boundary.map(({x,y})=>[x,y]);
    const d=STRIP_M/METRES_PER_UNIT;
    const rects={facing_corridor:[],shared_wall:[]};
    const n=poly.length;
    const outward=(a,b)=>{
      const L=Math.hypot(b[0]-a[0],b[1]-a[1]);
      let nn=[-(b[1]-a[1])/L,(b[0]-a[0])/L];
      const mid=[(a[0]+b[0])/2,(a[1]+b[1])/2];
      if(pointInPoly([mid[0]+nn[0]*d*0.1,mid[1]+nn[1]*d*0.1],poly))nn=[-nn[0],-nn[1]];
      return nn;
    };
    poly.forEach((a,i)=>{
      const t=edgeTypes[i];
      if(!(t in rects))return;
      const b=poly[(i+1)%n];
      if(Math.hypot(b[0]-a[0],b[1]-a[1])<1e-9)return;
      const nn=outward(a,b);
      rects[t].push([a,b,[b[0]+nn[0]*d,b[1]+nn[1]*d],[a[0]+nn[0]*d,a[1]+nn[1]*d]].map(([x,y])=>n2c(x,y)));
    });
    c.save();
    c.beginPath();
    c.rect(-1e5,-1e5,2e5,2e5);
    poly.forEach(([x,y],i)=>{const [px,py]=n2c(x,y);i===0?c.moveTo(px,py):c.lineTo(px,py);});
    c.closePath();
    c.clip('evenodd');   // the strips lie outside the unit
    rects.facing_corridor.forEach((r)=>{polyPath(c,r);c.fillStyle=FILL_HATCH(c);c.fill();});
    rects.shared_wall.forEach((r)=>{polyPath(c,r);c.fillStyle=PAL.ground;c.fill();c.fillStyle=FILL_HATCH_DENSE(c);c.fill();});
    c.restore();

    // Tags: one per run of collinear edges of one type, inside its strip (EXTERNAL just outside).
    const merged=[];
    poly.forEach((a,i)=>{
      const b=poly[(i+1)%n],t=edgeTypes[i]||null;
      const last=merged[merged.length-1];
      const tol=1e-6;
      const col=last&&last.t===t&&((Math.abs(last.a[0]-last.c[0])<tol&&Math.abs(a[0]-b[0])<tol&&Math.abs(a[0]-last.c[0])<tol)
        ||(Math.abs(last.a[1]-last.c[1])<tol&&Math.abs(a[1]-b[1])<tol&&Math.abs(a[1]-last.c[1])<tol));
      if(col)last.c=b;else merged.push({a,c:b,t});
    });
    const xs=poly.map((p)=>p[0]),ys=poly.map((p)=>p[1]);
    const cx=(Math.min(...xs)+Math.max(...xs))/2,cy=(Math.min(...ys)+Math.max(...ys))/2;
    const ent=getState().entrance;
    const entSnap=ent?snapToEdge(ent.x,ent.y):null;
    const entPt=entSnap?[entSnap.px,entSnap.py]:null;
    for(const e of merged){
      if(!e.t||!EDGE_TAG[e.t])continue;
      const L=Math.hypot(e.c[0]-e.a[0],e.c[1]-e.a[1]);
      if(L*METRES_PER_UNIT<0.8)continue;
      const mx=(e.a[0]+e.c[0])/2,my=(e.a[1]+e.c[1])/2;
      const vertical=Math.abs(e.c[0]-e.a[0])<1e-6;
      const strip=e.t==='facing_corridor'||e.t==='shared_wall';
      const off=(strip?STRIP_M/2:0.45)/METRES_PER_UNIT;
      let sx=mx,sy=my;
      if(entPt&&segDist(entPt,e.a,e.c)<0.003){
        // keep the tag clear of the entrance arrow: slide it along the edge, away from the door
        const ux=(e.c[0]-e.a[0])/L,uy=(e.c[1]-e.a[1])/L;
        const te=(entPt[0]-e.a[0])*ux+(entPt[1]-e.a[1])*uy;
        const step=2.2/METRES_PER_UNIT,margin=0.6/METRES_PER_UNIT;
        const tt=te>L/2?Math.max(margin,te-step):Math.min(L-margin,te+step);
        sx=e.a[0]+ux*tt;sy=e.a[1]+uy*tt;
      }
      const [px,py]=n2c(sx+(vertical?Math.sign(mx-cx)*off:0),sy+(vertical?0:Math.sign(my-cy)*off));
      c.save();
      c.translate(px,py);
      if(vertical)c.rotate(-Math.PI/2);
      c.font=`400 ${9.5/curZoom}px ${PAL.mono}`;
      try{c.letterSpacing='0.06em';}catch(_e){/* not supported */}
      c.textAlign='center';c.textBaseline='alphabetic';
      const w=c.measureText(EDGE_TAG[e.t]).width;
      if(strip){c.fillStyle=PAL.ground;c.fillRect(-w/2-4/curZoom,-9/curZoom,w+8/curZoom,12/curZoom);}
      c.fillStyle=PAL.inkA(0.6);
      c.fillText(EDGE_TAG[e.t],0,0);
      c.restore();
    }
  }

  // North arrow in a fixed screen corner (bottom right; the HUD covers the top right). Bearing is degrees clockwise
  // from canvas up; the canvas never rotates, so the arrow is the only place it shows.
  function drawNorthArrow(c,W,H,deg){
    const cx=W-44,cy=H-48,r=11;
    c.save();
    c.translate(cx,cy);
    c.rotate((Number.isFinite(deg)?deg:0)*Math.PI/180);
    c.beginPath();c.arc(0,0,r,0,Math.PI*2);
    c.strokeStyle=PAL.ink;c.lineWidth=0.75;c.setLineDash([]);c.stroke();
    c.beginPath();c.moveTo(0,-r);c.lineTo(4,4);c.lineTo(0,1);c.lineTo(-4,4);c.closePath();
    c.fillStyle=PAL.ink;c.fill();
    c.restore();
    c.save();
    c.translate(cx,cy);
    c.rotate((Number.isFinite(deg)?deg:0)*Math.PI/180);
    c.font=`600 10.5px ${PAL.mono}`;c.fillStyle=PAL.ink;c.textAlign='center';c.textBaseline='alphabetic';
    c.fillText('N',0,-r-5);
    c.restore();
  }

  function renderFloorPlate(c,state,W,H,devMode={},overlay=null){
    const floorPlate=state?.floor_plate||state;
    const boundary=floorPlate?.boundary;
    if(!Array.isArray(boundary)||boundary.length<3)return;
    const showElementIds=devMode?.showElementIds!==false;
    const showEdgeIndices=!!devMode?.showEdgeIndices;
    const layers=devMode?.floorPlateLayers||{};
    const showBoundary=layers.boundary!==false;
    const showCores=layers.cores!==false;
    const showCommonAreas=layers.commonAreas!==false;
    const showUnitBoundaries=layers.unitBoundaries!==false;
    const showGrid=layers.grid!==false;

    const pad=0.08;
    const xs=boundary.map(([x])=>x);
    const ys=boundary.map(([,y])=>y);
    const minX=Math.min(...xs),maxX=Math.max(...xs);
    const minY=Math.min(...ys),maxY=Math.max(...ys);
    const spanX=Math.max(maxX-minX,1e-6);
    const spanY=Math.max(maxY-minY,1e-6);
    // Plate geometry in mm: a length under 1000 is not a normalised editor unit (short edges were labelled x13.67).
    const linM=(v)=>Math.max(spanX,spanY)>1000?(Number.isFinite(v)&&v>0?v/1000:0):resolveLinearMetres(v);
    const usableW=W*(1-2*pad);
    const usableH=H*(1-2*pad);
    const scale=Math.min(usableW/spanX,usableH/spanY);
    const xOffset=(W-scale*spanX)/2-minX*scale;
    const yOffset=(H-scale*spanY)/2-minY*scale;
    const t=([x,y])=>[x*scale+xOffset,y*scale+yOffset];
    lastPlateT={scale,xOffset,yOffset};   // for click hit-tests on units (plate composition)
    plateDrawn=true;
    lastPlateScaleM=scale*(Math.max(spanX,spanY)>1000?1000:METRES_PER_UNIT);
    const centroid=(poly)=>{
      const n=poly.length;
      if(!n)return[0,0];
      let sx=0,sy=0;
      poly.forEach(([x,y])=>{sx+=x;sy+=y;});
      return[sx/n,sy/n];
    };
    const drawPoly=(poly,{fill=null,stroke=PAL.ink,lineWidth=1.5,dash=[]}={})=>{
      if(!Array.isArray(poly)||poly.length<3)return;
      c.beginPath();
      poly.forEach((pt,i)=>{
        const [cx,cy]=t(pt);
        i===0?c.moveTo(cx,cy):c.lineTo(cx,cy);
      });
      c.closePath();
      if(fill){
        c.fillStyle=fill;
        c.fill();
      }
      c.strokeStyle=stroke;
      c.lineWidth=lineWidth;
      c.setLineDash(dash);
      c.stroke();
      c.setLineDash([]);
    };

    // Structural grid first so all program geometry remains legible above it.
    const grid=floorPlate.structural_grid||{};
    if(showGrid){
      c.save();
      c.strokeStyle=PAL.inkA(0.15);
      c.lineWidth=0.5;
      c.setLineDash([5,5]);
      (grid.x_lines||[]).forEach((x)=>{
        const [x1,y1]=t([x,minY]);
        const [x2,y2]=t([x,maxY]);
        c.beginPath();c.moveTo(x1,y1);c.lineTo(x2,y2);c.stroke();
      });
      (grid.y_lines||[]).forEach((y)=>{
        const [x1,y1]=t([minX,y]);
        const [x2,y2]=t([maxX,y]);
        c.beginPath();c.moveTo(x1,y1);c.lineTo(x2,y2);c.stroke();
      });
      c.restore();
    }

    if(showBoundary){
      drawPoly(boundary,{fill:null,stroke:PAL.ink,lineWidth:0.75});
      const plateScaleM=scale*(Math.max(spanX,spanY)>1000?1000:METRES_PER_UNIT); // px per metre
      boundary.forEach(([x1,y1],index)=>{
        const [x2,y2]=boundary[(index+1)%boundary.length];
        const lenM=linM(Math.hypot(x2-x1,y2-y1));
        drawDimOutside(c,`${lenM.toFixed(1)} m`,t([x1,y1]),t([x2,y2]),outwardNormal(t([x1,y1]),t([x2,y2]),boundary.map(t),2),0.1*plateScaleM);
      });
    }

    const polyCentre=(poly)=>{
      const xs=poly.map(([x])=>x),ys=poly.map(([,y])=>y);
      return [(Math.min(...xs)+Math.max(...xs))/2,(Math.min(...ys)+Math.max(...ys))/2];
    };
    // --- Vertical core boxes (metres in the local frame; plate units may be mm or normalised) ---
    const unitM=Math.max(spanX,spanY)>1000?0.001:METRES_PER_UNIT; // metres per plate unit
    const inPoly=(pt,poly)=>{let ins=false;for(let a=0,b=poly.length-1;a<poly.length;b=a++){const [xi,yi]=poly[a],[xj,yj]=poly[b];if((yi>pt[1])!==(yj>pt[1])&&pt[0]<(xj-xi)*(pt[1]-yi)/(yj-yi)+xi)ins=!ins;}return ins;};
    // Local frame of a box: origin O at the door-side corner at the door end; eu along the long side away from that end; ev inward from the door side.
    const boxFrame=(poly,awayFrom)=>{
      const xs=poly.map(([x])=>x),ys=poly.map(([,y])=>y);
      const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
      const alongX=(x1-x0)>=(y1-y0);
      const probe=0.15/unitM,corr=(floorPlate.corridors||[]).map((k)=>k.polygon).filter(Boolean);
      const cx=(x0+x1)/2,cy=(y0+y1)/2;
      // Candidate door sides: the two long sides (square boxes: all four). Choose the side that touches a corridor.
      const sides=[];
      if(alongX||Math.abs((x1-x0)-(y1-y0))<1e-6){sides.push({n:[0,-1],mid:[cx,y0]},{n:[0,1],mid:[cx,y1]});}
      if(!alongX||Math.abs((x1-x0)-(y1-y0))<1e-6){sides.push({n:[-1,0],mid:[x0,cy]},{n:[1,0],mid:[x1,cy]});}
      let side=sides.find((sd)=>corr.some((cp)=>inPoly([sd.mid[0]+sd.n[0]*probe,sd.mid[1]+sd.n[1]*probe],cp)));
      if(!side&&awayFrom)side=sides.slice().sort((a,b)=>Math.hypot(a.mid[0]-awayFrom[0],a.mid[1]-awayFrom[1])-Math.hypot(b.mid[0]-awayFrom[0],b.mid[1]-awayFrom[1]))[0];
      if(!side)side=sides[0];
      const ev=[-side.n[0],-side.n[1]];                    // inward
      const eu0=[-ev[1],ev[0]];                            // a perpendicular, sign fixed below
      const lo=[x0,y0],hi=[x1,y1];
      const uAxis=Math.abs(eu0[0])>0?0:1;                  // 0 = u along x
      // Door end: the end farther from `awayFrom` (the other core), else the low end.
      let eu=eu0;
      const endLo=uAxis===0?[x0,side.mid[1]]:[side.mid[0],y0],endHi=uAxis===0?[x1,side.mid[1]]:[side.mid[0],y1];
      const dLo=awayFrom?Math.hypot(endLo[0]-awayFrom[0],endLo[1]-awayFrom[1]):0,dHi=awayFrom?Math.hypot(endHi[0]-awayFrom[0],endHi[1]-awayFrom[1]):-1;
      const startHi=dHi>dLo;
      const O=startHi?endHi:endLo;
      eu=uAxis===0?[startHi?-1:1,0]:[0,startHi?-1:1];
      const L=(uAxis===0?x1-x0:y1-y0)*unitM,W=(uAxis===0?y1-y0:x1-x0)*unitM;
      const P=(u,v)=>t([O[0]+(eu[0]*u+ev[0]*v)/unitM,O[1]+(eu[1]*u+ev[1]*v)/unitM]);
      return {L,W,P,side,eu,ev};
    };
    const fillQuad=(P,u0,v0,u1,v1,color)=>{
      c.beginPath();[[u0,v0],[u1,v0],[u1,v1],[u0,v1]].forEach(([u,v],i)=>{const [a,b]=P(u,v);i?c.lineTo(a,b):c.moveTo(a,b);});
      c.closePath();c.fillStyle=color;c.fill();
    };
    const seg=(P,u0,v0,u1,v1)=>{const [a,b]=P(u0,v0),[d,e]=P(u1,v1);c.moveTo(a,b);c.lineTo(d,e);};
    // Turned stair (rule 5): short side on the corridor. Frame origin on that short side; u runs inward along
    // the long side, v across the short side.
    const turnedFrame=(poly)=>{
      const xs=poly.map(([x])=>x),ys=poly.map(([,y])=>y);
      const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
      const alongX=(x1-x0)>=(y1-y0);
      const probe=0.15/unitM,corr=(floorPlate.corridors||[]).map((k)=>k.polygon).filter(Boolean);
      const cx=(x0+x1)/2,cy=(y0+y1)/2;
      const ends=alongX?[{n:[-1,0],mid:[x0,cy],O:[x0,y0]},{n:[1,0],mid:[x1,cy],O:[x1,y0]}]
                       :[{n:[0,-1],mid:[cx,y0],O:[x0,y0]},{n:[0,1],mid:[cx,y1],O:[x0,y1]}];
      const end=ends.find((sd)=>corr.some((cp)=>inPoly([sd.mid[0]+sd.n[0]*probe,sd.mid[1]+sd.n[1]*probe],cp)))||ends[0];
      const eu=[-end.n[0],-end.n[1]];                      // inward, along the long side
      const ev=alongX?[0,1]:[1,0];                         // across the short side
      const L=(alongX?x1-x0:y1-y0)*unitM,W=(alongX?y1-y0:x1-x0)*unitM;
      const O=end.O;
      const P=(u,v)=>t([O[0]+(eu[0]*u+ev[0]*v)/unitM,O[1]+(eu[1]*u+ev[1]*v)/unitM]);
      return {L,W,P};
    };
    const drawStairBox=(poly,awayFrom,turned)=>{
      const {L,W,P}=turned?turnedFrame(poly):boxFrame(poly,awayFrom);
      const w=0.2,tread=0.3,doorU0=0.4,doorU1=1.4;
      c.save();c.lineJoin='miter';
      fillQuad(P,0,0,L,W,PAL.ink);                          // outer wall, outer size
      fillQuad(P,w,w,L-w,W-w,PAL.ground);                   // inside
      if(turned)fillQuad(P,-0.01,doorU0,w+0.01,doorU1,PAL.ground); // door opening in the short wall on the corridor
      else fillQuad(P,doorU0,-0.01,doorU1,w+0.01,PAL.ground);    // door opening in the wall
      const n=Math.max(2,Math.floor((L-2*w-2*1.45)/tread+1e-6)),flight=n*tread,land=(L-2*w-flight)/2;
      const f0=w+land,f1=f0+flight,vm=W/2,h=(W-2*w)/2;
      c.strokeStyle=PAL.ink;c.lineWidth=0.75;c.setLineDash([]);
      c.beginPath();for(let k=0;k<=n;k++){const u=f0+k*tread;seg(P,u,k===0?vm:w,u,k===n?vm:W-w);}c.stroke();
      c.beginPath();seg(P,f0,vm,f1,vm);c.stroke();          // dividing line between the flights
      // Walking path with arrowhead on the upper flight (tip at f0).
      const v1c=w+h/2,v2c=W-w-h/2,uT=f1+0.46;
      c.beginPath();seg(P,f0,v2c,uT,v2c);seg(P,uT,v2c,uT,v1c);seg(P,uT,v1c,f0,v1c);
      seg(P,f0,v2c,f0+0.6,W-w);seg(P,f0,v2c,f0+0.6,vm);c.stroke();
      // Door: jambs, leaf and swing (1.0 m opening, 0.4 m from the end, leaf open to 85 deg inside).
      const lenL=0.98;
      if(turned){
        // Door on the short side: jambs across the short wall, leaf open inward along the long side.
        c.beginPath();seg(P,0,doorU0,w,doorU0);seg(P,0,doorU1,w,doorU1);c.stroke();
        const hu=0.14,hv=doorU0+0.01;
        fillQuad(P,hu,hv,hu+lenL,hv+0.08,PAL.ink);
        c.beginPath();
        for(let i=0;i<=16;i++){const a=(85.3*Math.PI/180)*i/16;const [x,y]=P(hu+lenL*Math.sin(a),hv+lenL*Math.cos(a));i?c.lineTo(x,y):c.moveTo(x,y);}
        c.lineWidth=0.5;c.stroke();
      }else{
        c.beginPath();seg(P,doorU0,0,doorU0,w);seg(P,doorU1,0,doorU1,w);c.stroke();
        const hu=doorU0+0.01,hv=0.14;
        fillQuad(P,hu,hv,hu+0.08,hv+lenL,PAL.ink);
        c.beginPath();
        for(let i=0;i<=16;i++){const a=(85.3*Math.PI/180)*i/16;const [x,y]=P(hu+lenL*Math.cos(a),hv+lenL*Math.sin(a));i?c.lineTo(x,y):c.moveTo(x,y);}
        c.lineWidth=0.5;c.stroke();
      }
      c.restore();
    };
    const drawLiftBox=(poly,cars)=>{
      const {L,W,P}=boxFrame(poly,null);
      // cars side by side along the long side (rule 5 double lift); without a count, a box 1.5x as long as deep has two
      const n=cars||((L>=1.5*W-1e-6)?2:1);
      const w=0.2,doorW=0.9,cl=(L-w*(n+1))/n;
      c.save();c.lineJoin='miter';
      fillQuad(P,0,0,L,W,PAL.ink);
      for(let k=0;k<n;k++){
        const u0=w+k*(cl+w),d0=u0+(cl-doorW)/2;
        fillQuad(P,u0,w,u0+cl,W-w,PAL.ground);
        fillQuad(P,d0,-0.01,d0+doorW,w+0.01,PAL.ground);    // door on the side facing the corridor
        c.strokeStyle=PAL.ink;c.lineWidth=0.75;c.setLineDash([]);
        c.beginPath();seg(P,d0,0,d0,w);seg(P,d0+doorW,0,d0+doorW,w);c.stroke();
        const m=0.1,a0=u0+m,a1=u0+cl-m,b0=w+m,b1=W-w-m;     // car outline with its cross
        c.beginPath();[[a0,b0],[a1,b0],[a1,b1],[a0,b1],[a0,b0]].forEach(([u,v],i)=>{const [x,y]=P(u,v);i?c.lineTo(x,y):c.moveTo(x,y);});
        seg(P,a0,b0,a1,b1);seg(P,a1,b0,a0,b1);c.stroke();
      }
      c.restore();
    };
    if(showCommonAreas){
      (floorPlate.corridors||[]).forEach((corridor)=>{
        drawPoly(corridor.polygon,{fill:FILL_HATCH(c),stroke:PAL.ink,lineWidth:0.75});
      });
    }

    if(showCores){
      (floorPlate.cores||[]).forEach((core)=>{
        if(core.stair_polygon||core.lift_polygon){
          // Circulation-first layout: stair and lift boxes drawn as the vertical-core reference (ref-docs/vertical-core-refs.dxf).
          const liftPolyAll=(floorPlate.cores||[]).map((k)=>k.lift_polygon).find(Boolean)||null;
          if(core.stair_polygon){
            drawStairBox(core.stair_polygon,liftPolyAll?polyCentre(liftPolyAll):null,!!core.stair_turned);
            const [scx,scy]=t(polyCentre(core.stair_polygon));
            drawLabel(c,'STAIR',scx,scy+4/curZoom);
          }
          if(core.lift_polygon){
            drawLiftBox(core.lift_polygon,core.lift_cars);
            const lx=core.lift_polygon.map(([x])=>x),ly=core.lift_polygon.map(([,y])=>y);
            const [,b0]=t([Math.min(...lx),Math.min(...ly)]),[,b1]=t([Math.max(...lx),Math.max(...ly)]);
            const [cx,cy]=t(polyCentre(core.lift_polygon));
            drawLabel(c,'LIFT',cx,cy+(b1-b0)/2+7/curZoom);
          }
          return;
        }
        if(core.service_polygon&&core.lobby_polygon){
          // Core block = stair + lift zone (solid ink, no doors) and lobby (hatch, doors open off it).
          drawPoly(core.lobby_polygon,{fill:FILL_HATCH(c),stroke:PAL.ink,lineWidth:0.75});
          drawPoly(core.service_polygon,{fill:PAL.ink,stroke:PAL.ink,lineWidth:0.75});
          const [sx,sy]=t(polyCentre(core.service_polygon));
          const [lx,ly]=t(polyCentre(core.lobby_polygon));
          drawLabel(c,'CORE',sx,sy+4/curZoom,{fill:PAL.ground,halo:false});
          drawLabel(c,'LOBBY',lx,ly+4/curZoom);
          return;
        }
        drawPoly(core.polygon,{fill:PAL.inkA(0.16),stroke:PAL.ink,lineWidth:1.25});
        const [cx,cy]=t(polyCentre(core.polygon));
        drawLabel(c,'CORE',cx,cy+4/curZoom);
      });
      // Corridor labels sit above the hatch, after the cores so a core never covers one.
      if(showCommonAreas)(floorPlate.corridors||[]).forEach((corridor)=>{
        if(corridor.role==='landing')return;
        const [cx,cy]=t(polyCentre(corridor.polygon));
        drawLabel(c,'CORRIDOR',cx,cy+4/curZoom);
      });
    }else if(showCommonAreas){
      (floorPlate.corridors||[]).forEach((corridor)=>{
        if(corridor.role==='landing')return;
        const [cx,cy]=t(polyCentre(corridor.polygon));
        drawLabel(c,'CORRIDOR',cx,cy+4/curZoom);
      });
    }

    if(showUnitBoundaries){
      const wallPx=(Math.max(spanX,spanY)>1000?200:200/(METRES_PER_UNIT*1000))*scale;
      const drawUnitHalo=(unit)=>{
        if(overlay?.selectedUnit==null||unit.id!==overlay.selectedUnit||!Array.isArray(unit.polygon)||unit.polygon.length<3)return;
        c.save();
        polyPath(c,unit.polygon.map(t));
        c.strokeStyle=PAL.cyan;c.lineWidth=wallPx+3/curZoom;c.lineJoin='miter';c.setLineDash([]);
        c.stroke();
        c.restore();
      };
      // The selected unit is drawn last, so its halo is not covered by a neighbour's room tones.
      const unitOrder=(floorPlate.units||[]).map((_u,i)=>i);
      const selUnitId=overlay?.selectedUnit??null;
      if(selUnitId!=null)unitOrder.sort((a,b)=>((floorPlate.units[a].id===selUnitId)-(floorPlate.units[b].id===selUnitId)));
      unitOrder.forEach((unitIdx)=>{
        const unit=floorPlate.units[unitIdx];
        const poly=unit.polygon;

        // Plate composition: the unit's generated rooms (floorPlate.composed[unitIdx], mm), toned by
        // room group under the walls, with abbreviations over them. The walls give the edges.
        const composedUnit=floorPlate.composed?.[unitIdx];
        const composedRooms=composedUnit?.rooms||[];
        const [ux,uy]=t(centroid(poly));
        if(!composedRooms.length){
          // No generated layout yet: the unit outline in ink, with its name and area.
          drawUnitHalo(unit);
          drawPoly(poly,{fill:null,stroke:PAL.ink,lineWidth:1.25});
        }else{
          const roomsPx=composedRooms.filter((room)=>Array.isArray(room.polygon)&&room.polygon.length>=3)
            .map((room)=>({room,kind:roomKind(room),px:room.polygon.map(t)}));
          roomsPx.forEach(({kind,px})=>{
            const fillS=roomFillStyle(c,kind);
            if(fillS){polyPath(c,px);c.fillStyle=fillS;c.fill();}
          });
          // Selected unit: a cyan halo around its outer wall (external wall 200 mm + 3 px), under the walls.
          drawUnitHalo(unit);
          // Failing rooms: a magenta band inside the wall face.
          if(composedUnit.failing?.length){
            drawStateBands(c,composedRooms.filter((r)=>Array.isArray(r.polygon)&&r.polygon.length>=3).map((r)=>({id:r.id,polyMm:r.polygon})),
              composedUnit.walls,t,new Set(composedUnit.failing),null);
          }
          if(composedUnit.walls){
            drawWallGeometry(c,composedUnit.walls,t,PAL.ink,null,PAL.ink,0.75);
            drawDoorSymbols(c,composedUnit.walls,t,roomsPx.map(({kind,px})=>({px,kind})));
          }else{
            roomsPx.forEach(({px})=>{polyPath(c,px);c.strokeStyle=PAL.ink;c.lineWidth=1;c.setLineDash([]);c.stroke();});
          }
          // As in the mockup: the largest living room carries the unit tag as its main label
          // ("U1 2B1b 5/7"), with LIV on a muted line underneath. Other rooms keep their own label.
          const living=roomsPx.filter((r)=>r.kind==='living')
            .sort((a,b)=>polygonArea(b.room.polygon)-polygonArea(a.room.polygon))[0];
          const tag=composedUnit.badge;
          roomsPx.forEach((entry)=>{
            if(entry===living&&tag)return;
            const lp=labelPoint(entry.px);
            if(lp.r*curZoom<12)return;
            drawLabel(c,KIND_ABBR[entry.kind]||String(entry.room.label||'').slice(0,4).toUpperCase(),lp.p[0],lp.p[1]+4/curZoom);
          });
          if(tag){
            const anchor=living?labelPoint(living.px).p:[ux,uy];
            const name=tag.tag||String(tag.text||'').toUpperCase();
            drawLabel(c,tag.score?`${name} ${tag.score}`:name,anchor[0],anchor[1]-4/curZoom,{size:11});
            if(living)drawLabel(c,'LIV',anchor[0],anchor[1]+10/curZoom,{weight:400,fill:PAL.inkA(0.6)});
          }
          const briefTxt=floorPlate.briefs?.[unit.id];
          if(briefTxt){
            const anchor=living?labelPoint(living.px).p:[ux,uy];
            drawLabel(c,briefTxt,anchor[0],anchor[1]+24/curZoom,{weight:400,size:9.5,fill:PAL.inkA(0.75)});
            const sugTxt=floorPlate.suggestions?.[unit.id];
            if(sugTxt)drawLabel(c,sugTxt,anchor[0],anchor[1]+35/curZoom,{weight:400,size:9.5,fill:PAL.inkA(0.55)});
          }
        }

        if(showEdgeIndices&&Array.isArray(unit.typed_edges)){
          unit.typed_edges.forEach((typedEdge)=>{
            const edgeIndex=typedEdge.edge_index;
            if(!Array.isArray(poly)||!poly.length||typeof edgeIndex!=='number')return;
            const from=poly[edgeIndex];
            const to=poly[(edgeIndex+1)%poly.length];
            if(!from||!to)return;
            const [x1,y1]=t(from);
            const [x2,y2]=t(to);
            drawLabel(c,`e${edgeIndex}`,(x1+x2)/2,(y1+y2)/2-4/curZoom,{weight:400,size:9.5,fill:PAL.inkA(0.6)});
          });
        }

        const labelType=unit.type||'unit';
        const unitLabel=showElementIds?`${String(unit.id||'unit').toUpperCase()} ${labelType}`:labelType;
        if(!composedRooms.length){
          drawLabel(c,unitLabel,ux,uy-2/curZoom,{size:11});
          const area=resolveUnitAreaM2(unit,poly);
          drawLabel(c,`${area.toFixed(1)} m²`,ux,uy+12/curZoom,{weight:400,fill:PAL.inkA(0.6)});
          const briefTxt=floorPlate.briefs?.[unit.id];
          if(briefTxt){
            drawLabel(c,briefTxt,ux,uy+24/curZoom,{weight:400,size:9.5,fill:PAL.inkA(0.75)});
            const sugTxt=floorPlate.suggestions?.[unit.id];
            if(sugTxt)drawLabel(c,sugTxt,ux,uy+35/curZoom,{weight:400,size:9.5,fill:PAL.inkA(0.55)});
          }
        }

        // Retrieved plan id, when a layout has been retrieved for this unit.
        // Makes it readable at a glance which units drew the SAME source plan
        // — common on a slab of repeated bays, where identical unit geometry
        // legitimately retrieves the same match — and lets any single result
        // be traced back to its RPlan entry.
        const retrievedPlanName=floorPlate.unitPlans?.[unitIdx]?.name;
        if(retrievedPlanName){
          drawLabel(c,`plan ${retrievedPlanName}`,ux,uy+24/curZoom,{weight:400,size:9.5,fill:PAL.inkA(0.6)});
        }

        // Edge dimension labels
        for(let i=0;i<poly.length;i++){
          const from=poly[i];
          const to=poly[(i+1)%poly.length];
          const lenM=linM(Math.hypot(to[0]-from[0],to[1]-from[1]));
          if(lenM<0.05||composedRooms.length)continue;
          const label=`${lenM.toFixed(2)} m`;
          const [x1,y1]=t(from);
          const [x2,y2]=t(to);
          const mx=(x1+x2)/2;
          const my=(y1+y2)/2;
          const edgeAngle=Math.atan2(y2-y1,x2-x1);
          // Perpendicular offset inward toward polygon centroid
          const perpAngle=edgeAngle-Math.PI/2;
          const testX=mx+Math.cos(perpAngle)*8;
          const testY=my+Math.sin(perpAngle)*8;
          const sign=((testX-ux)**2+(testY-uy)**2)<((mx-ux)**2+(my-uy)**2)?1:-1;
          const INSET=10/curZoom;
          let a=edgeAngle;
          if(a>Math.PI/2||a<=-Math.PI/2)a+=Math.PI;
          drawLabel(c,label,mx+Math.cos(perpAngle)*INSET*sign,my+Math.sin(perpAngle)*INSET*sign+3/curZoom,{weight:400,size:10,fill:PAL.inkA(0.6),rotate:a});
        }

        // Entrance door symbol, before a layout exists (a composed unit draws its door from the walls):
        // a hollow square on the corridor-facing edge and the leaf and swing into the unit, in ink.
        if(!composedRooms.length&&Array.isArray(unit.entrance_point)){
          const [ex,ey]=t(unit.entrance_point);
          const facingEdge=(unit.typed_edges||[]).find(e=>e.type==='facing_corridor');
          let edgeAngle=0;
          if(facingEdge!=null&&Array.isArray(poly)){
            const ei=facingEdge.edge_index;
            const fp=poly[ei]; const tp=poly[(ei+1)%poly.length];
            if(fp&&tp){
              const[fx1,fy1]=t(fp); const[fx2,fy2]=t(tp);
              edgeAngle=Math.atan2(fy2-fy1,fx2-fx1);
            }
          }
          // Perpendicular direction pointing into the unit (away from corridor)
          const inward=edgeAngle+Math.PI/2;
          const testX=ex+Math.cos(inward)*6; const testY=ey+Math.sin(inward)*6;
          const inwardSign=((testX-ux)**2+(testY-uy)**2)<((ex-ux)**2+(ey-uy)**2)?1:-1;
          const perpIn=inward+(inwardSign<0?Math.PI:0);
          const DOOR_PX=Math.max(5, 900*scale);
          c.save();
          c.translate(ex,ey);
          c.strokeStyle=PAL.ink;c.setLineDash([]);
          c.lineWidth=1.25;
          c.beginPath();c.moveTo(0,0);c.lineTo(Math.cos(perpIn)*DOOR_PX, Math.sin(perpIn)*DOOR_PX);c.stroke();
          c.lineWidth=0.5;
          c.beginPath();c.arc(0,0,DOOR_PX,perpIn-Math.PI/2,perpIn,false);c.stroke();
          c.restore();
        }

        // Render retrieved apartment layout for this unit if available.
        // Keyed by POSITION, not unit.id — the generator does not guarantee
        // unique ids (a double-loaded slab repeats unit-0..n once per zone),
        // so keying by id silently collapsed multiple units onto one entry
        // and left the rest of the floor blank. Both sides walk
        // floorPlate.units in the same order, so the index is a reliable join.
        const unitPlan=floorPlate.unitPlans?.[unitIdx];
        if(unitPlan){
          (unitPlan.rooms||[]).forEach((room)=>{
            const rpoly=room.polygon;
            if(!Array.isArray(rpoly)||rpoly.length<3)return;
            const fillS=roomFillStyle(c,roomKind(room));
            polyPath(c,rpoly.map(t));
            if(fillS){c.fillStyle=fillS;c.fill();}
            c.strokeStyle=PAL.inkA(0.3);
            c.lineWidth=0.75;
            c.setLineDash([]);
            c.stroke();
            // Step 2 viability flags: overlay the room red so a non-viable room
            // (no daylight / no access) is seen, not read as an id. Base fill
            // stays visible underneath so the room type is still legible.
            if(Array.isArray(room.flags)&&room.flags.length){
              strokeBand(c,[rpoly.map(t)],PAL.magenta,false);
            }
          });
        }
      });
    }

    if(showUnitBoundaries){
      // Leftover pieces merged into a unit (rule 8): semi-transparent orange with a thin outline, above the unit fill.
      (floorPlate.merged||[]).forEach((piece)=>{
        drawPoly(piece.polygon,{fill:'rgba(240,140,30,0.45)',stroke:'rgb(220,110,0)',lineWidth:0.75});
      });
    }

    // Voids behind a turned stair (rule 7): open to the sky, drawn as ground with a dashed outline.
    (floorPlate.voids||[]).forEach((v)=>{
      drawPoly(v.polygon,{fill:PAL.ground,stroke:PAL.ink,lineWidth:0.75,dash:[3,2]});
      const [vx,vy]=t(polyCentre(v.polygon));
      drawLabel(c,'VOID',vx,vy);
    });

    if(showCommonAreas){
      (floorPlate.unresolved_regions||[]).forEach((region)=>{
        drawPoly(region,{fill:PAL.inkA(0.12),stroke:PAL.ink,lineWidth:1.5,dash:[4,3]});
      });
    }

    const showOffsetPreview=layers.offsetPreview!==false;
    const offsetResult=devMode?.offsetSubdivision?.latestRegions;
    const activeOffset=offsetResult?.active_sample || offsetResult;
    if(showOffsetPreview&&activeOffset?.status==='ok'){
      (activeOffset.projected_unit_boundaries||[]).forEach((item)=>{
        const line=item.line;
        if(!Array.isArray(line)||line.length<2)return;
        const [a,b]=line;
        const [x1,y1]=t(a);
        const [x2,y2]=t(b);
        c.beginPath();
        c.moveTo(x1,y1);
        c.lineTo(x2,y2);
        c.strokeStyle=PAL.inkA(0.85);
        c.lineWidth=1.5;
        c.setLineDash([6,4]);
        c.stroke();
        c.setLineDash([]);
      });

      (activeOffset.apartment_strips||[]).forEach((strip)=>{
        (strip.polygons||[]).forEach((poly)=>{
          drawPoly(poly,{fill:PAL.inkA(0.04),stroke:PAL.inkA(0.45),lineWidth:1,dash:[3,2]});
        });
      });

      (activeOffset.corner_bays||[]).forEach((bay)=>{
        drawPoly(bay.polygon,{fill:PAL.inkA(0.08),stroke:PAL.inkA(0.75),lineWidth:1,dash:[2,2]});
      });

      (activeOffset.inner_polygons||[]).forEach((region)=>{
        drawPoly(region.polygon,{fill:PAL.inkA(0.04),stroke:PAL.ink,lineWidth:1.5,dash:[6,3]});
      });

      const primary=activeOffset.primary_inner_polygon;
      if(primary?.polygon?.length){
        const [cx,cy]=t(centroid(primary.polygon));
        c.fillStyle=PAL.ink;
        c.font='9px monospace';
        c.textAlign='center';
        c.fillText(`offset ${activeOffset.depth_m?.toFixed?.(1)??'n/a'}m`,cx,cy-8);
        c.fillText(`inner ${activeOffset.diagnostics?.inner_region_count||0}`,cx,cy+3);
        c.fillText(`proj ${activeOffset.projected_unit_boundaries?.length||0}`,cx,cy+14);
      }
    }
  }

  function polygonArea(poly){
    if(!Array.isArray(poly)||poly.length<3)return 0;
    let sum=0;
    for(let i=0;i<poly.length;i++){
      const [x1,y1]=poly[i];
      const [x2,y2]=poly[(i+1)%poly.length];
      sum+=x1*y2-x2*y1;
    }
    return Math.abs(sum)*0.5;
  }

  function resolveLinearMetres(value){
    if(!Number.isFinite(value)||value<=0)return 0;
    // Generated floor-plate API geometry is in mm, while editor coordinates are normalized units.
    if(value>1000)return value/1000;
    return value*METRES_PER_UNIT;
  }

  function resolveUnitAreaM2(unit,poly){
    const fromModel=Number.isFinite(unit?.area)?unit.area:null;
    const fromPoly=polygonArea(poly);
    const raw=fromModel??fromPoly;
    // Generated API polygons are in millimetres, so convert mm2 -> m2 when values are large.
    if(raw>100000)return raw/1_000_000;
    return raw;
  }

  function drawScaleGrid(c,W,H){
    const gridM=3;
    const step=gridM/METRES_PER_UNIT;
    c.save();c.strokeStyle=PAL.inkA(0.06);c.lineWidth=0.5;c.setLineDash([]);
    // Draw extra range so grid covers canvas when panned or zoomed out
    for(let x=-5;x<=6;x+=step){
      const [px]=n2c(x,0);
      c.beginPath();c.moveTo(px,-99999);c.lineTo(px,99999);c.stroke();
    }
    for(let y=-5;y<=6;y+=step){
      const [,py]=n2c(0,y);
      c.beginPath();c.moveTo(-99999,py);c.lineTo(99999,py);c.stroke();
    }
    c.restore();
  }

  function drawScaleBar(c,W,H,zoom=1){
    // Base logical scale: how many logical pixels per normalised unit
    const sc=Math.min(W,H)*(1-2*0.07);
    // At current zoom: sc*zoom screen pixels per normalised unit = 18 m
    // Pick a nice round bar length that targets ~80 screen pixels
    const targetPx=80;
    const metresPerScreenPx=METRES_PER_UNIT/(sc*zoom);
    const barMetresExact=targetPx*metresPerScreenPx;
    // Round to a nice number
    const mag=Math.pow(10,Math.floor(Math.log10(Math.max(barMetresExact,0.01))));
    let barM=mag;
    for(const m of[1,2,2.5,5,10]){if(m*mag<=barMetresExact*1.8)barM=m*mag;}
    const barPx=barM*(sc*zoom)/METRES_PER_UNIT;
    const ox=24,oy=H-24;
    const tickH=4;
    const label=barM>=1000?`${barM/1000} km`:`${barM} m`;
    c.save();
    c.fillStyle=PAL.ground;c.fillRect(ox-6,oy-12,barPx+44,36);
    c.strokeStyle=PAL.ink;c.lineWidth=1.5;c.setLineDash([]);
    c.beginPath();c.moveTo(ox,oy);c.lineTo(ox+barPx,oy);c.stroke();
    c.lineWidth=1;
    c.beginPath();c.moveTo(ox,oy-tickH);c.lineTo(ox,oy+tickH);c.stroke();
    c.beginPath();c.moveTo(ox+barPx,oy-tickH);c.lineTo(ox+barPx,oy+tickH);c.stroke();
    c.fillStyle=PAL.ink;c.font=`600 10.5px ${PAL.mono}`;c.textBaseline='alphabetic';
    c.textAlign='center';
    c.fillText('0',ox,oy+16);
    c.fillText(label,ox+barPx,oy+16);
    // Zoom level indicator when not at 1:1 (dev mode only)
    if(Math.abs(zoom-1)>0.01&&document.body.classList.contains('dev')){
      c.textAlign='left';
      c.font=`400 10.5px ${PAL.mono}`;c.fillStyle=PAL.inkA(0.6);
      c.fillText(`${zoom.toFixed(2)}×`,ox+barPx+34,oy+16);
    }
    c.restore();
  }

  function drawBoundaryOverlay(prominent=false){
    const { boundary, closed, mode }=getState();
    if(!boundary.length)return;
    if(boundary.length>=3&&closed){
      ctx.beginPath();
      boundary.forEach(({x,y},i)=>{
        const [cx,cy]=n2c(x,y);
        i===0?ctx.moveTo(cx,cy):ctx.lineTo(cx,cy);
      });
      ctx.closePath();
      // In Fit tab: show a light fill so the target shape reads clearly.
      ctx.fillStyle=prominent?PAL.inkA(0.05):'rgba(0,0,0,0)';
      ctx.fill();
    }
    if(boundary.length>=2){
      ctx.beginPath();
      boundary.forEach(({x,y},i)=>{
        const [cx,cy]=n2c(x,y);
        i===0?ctx.moveTo(cx,cy):ctx.lineTo(cx,cy);
      });
      if(closed)ctx.closePath();
      ctx.strokeStyle=PAL.ink;
      ctx.lineWidth=prominent?2:1.25;
      ctx.setLineDash(prominent?[]:[6,4]);
      ctx.stroke();ctx.setLineDash([]);
    }
    if(mode==='draw'||!closed)boundary.forEach(({x,y},i)=>{
      const [cx,cy]=n2c(x,y);
      ctx.beginPath();ctx.rect(cx-3,cy-3,6,6);
      ctx.fillStyle=i===0?PAL.ink:PAL.ground;ctx.fill();
      ctx.strokeStyle=PAL.ink;ctx.lineWidth=1.25;ctx.setLineDash([]);ctx.stroke();
    });
  }

  // Retrieved plan -> ctx px (same fit box and rot/mirror/offset convention for fills, openings and labels).
  function fpTransform(fp,W,H,rot,offset,mirror,fit=false){
    const pad=0.07;
    const sc=Math.min(W,H)*(1-2*pad);
    const ox=(W-sc)/2,oy=(H-sc)/2;
    const bdry=fp.boundary||[];
    const cen=(rot||mirror)?bdryCenter(bdry):null;
    const place=([x,y])=>{
      // y-flip, not x-flip — matches geo_ent_num_retrieval.retrieve()'s
      // actual mirror convention (conj() = angle negation). See 2026-08-11.
      if(mirror)y=2*cen[1]-y;
      if(rot)[x,y]=rotatePtAround([x,y],rot,cen);
      return [x,y];
    };
    if(fit&&bdry.length){
      // Thumbnails: the plan boundary fills the tile.
      const q=bdry.map(place);
      const x0=Math.min(...q.map((p)=>p[0])),x1=Math.max(...q.map((p)=>p[0]));
      const y0=Math.min(...q.map((p)=>p[1])),y1=Math.max(...q.map((p)=>p[1]));
      const k=Math.min(W,H)*0.88/Math.max(x1-x0,y1-y0,1e-9);
      return (p)=>{const [x,y]=place(p);return [(x-x0)*k+(W-(x1-x0)*k)/2,(y-y0)*k+(H-(y1-y0)*k)/2];};
    }
    return (p)=>{const [x,y]=place(p);return [(x+offset[0])*sc+ox,(y+offset[1])*sc+oy];};
  }
  // Room kind of a retrieved-plan room (source type id first, then the label).
  function fpRoomKind(room){
    const st=room.source_type??room.type;
    return KIND_BY_ID[st]||roomKind(room);
  }
  // Line unit: ctx px for one screen px. Thumbnails are drawn at W px and shown at 52 px.
  function fpUnit(opts,W){
    if(opts.thumb)return W/52;
    return (opts.lineUnit)||1/curZoom;
  }
  // An opening in the wall: a ground-filled gap over the bbox, then ink lines.
  // Window: two thin lines along the long sides. Door: a jamb tick across each end.
  function drawOpening(c,rect,kind,u){
    const [x,y,w,h]=rect;
    if(!(w>0||h>0))return;
    c.save();c.setLineDash([]);
    c.fillStyle=PAL.ground;c.fillRect(x,y,w,h);
    c.strokeStyle=PAL.ink;c.lineWidth=0.75*u;c.lineCap='butt';
    const horiz=w>=h;
    c.beginPath();
    if(kind==='window'){
      if(horiz){c.moveTo(x,y);c.lineTo(x+w,y);c.moveTo(x,y+h);c.lineTo(x+w,y+h);}
      else{c.moveTo(x,y);c.lineTo(x,y+h);c.moveTo(x+w,y);c.lineTo(x+w,y+h);}
    }else{
      if(horiz){c.moveTo(x,y);c.lineTo(x,y+h);c.moveTo(x+w,y);c.lineTo(x+w,y+h);}
      else{c.moveTo(x,y);c.lineTo(x+w,y);c.moveTo(x,y+h);c.lineTo(x+w,y+h);}
    }
    c.stroke();
    c.restore();
  }

  // Room labels of a retrieved plan: KIND_ABBR in Plex Mono, no index suffix unless dev. With a graph layer on
  // (opts.nodes: room id -> node px) the label sits 21 px under its node; otherwise at the point farthest from the walls.
  function drawFPLabels(c,fp,W,H,rot=0,offset=[0,0],mirror=false,opts={}){
    if(!PAL)PAL=readPalette();
    const t=fpTransform(fp,W,H,rot,offset,mirror);
    const cs=opts.containScale||null;
    const sp=(p)=>cs?[cs.pivot[0]+cs.s*(p[0]-cs.pivot[0]),cs.pivot[1]+cs.s*(p[1]-cs.pivot[1])]:p;
    const showCommon=opts.showCommon??true;
    const z=curZoom;
    (fp.rooms||[]).forEach((room)=>{
      const st=room.source_type??room.type;
      if(!showCommon&&COMMON_AREA_TYPES.has(st))return;
      if(!room.polygon||room.polygon.length<3)return;
      const kind=fpRoomKind(room);
      const px=room.polygon.map((p)=>sp(t(p)));
      const lp=labelPoint(px);
      if(lp.r*z<14)return;
      const node=opts.nodes?opts.nodes[String(room.id)]:null;
      const [lx,ly]=node?[node[0],node[1]+21/z]:[lp.p[0],lp.p[1]+4/z];
      const abbr=KIND_ABBR[kind]||String(room.label??st??'').slice(0,4).toUpperCase();
      drawLabel(c,opts.dev?`${abbr}(${st})`:abbr,lx,ly);
    });
  }

  function drawFP(c,fp,W,H,dark,showClipped,rot=0,offset=[0,0],mirror=false,opts={}){
    const { hoveredRoom, dragState }=getState();
    if(!PAL||opts.thumb)PAL=readPalette();   // thumbnails can repaint before the main render refreshes the palette (theme switch)
    const rooms=fp.rooms||[];
    const bdry=fp.boundary||[];
    if(!bdry.length)return;
    const showBdry=opts.showBdry??true;
    const showCommon=opts.showCommon??true;
    const hiliteRoom=opts.hiliteRoom??null;
    const u=fpUnit(opts,W);
    const t=fpTransform(fp,W,H,rot,offset,mirror,!!opts.thumb);
    c.save();
    c.lineJoin='miter';
    rooms.forEach((room,ri)=>{
      const st=room.source_type??room.type;
      if(!showCommon&&COMMON_AREA_TYPES.has(st))return;
      if(!room.polygon||room.polygon.length<3)return;
      const pts=room.polygon.map(t);
      c.beginPath();
      pts.forEach(([cx,cy],i)=>{i===0?c.moveTo(cx,cy):c.lineTo(cx,cy);});
      c.closePath();
      let fill=roomFillStyle(c,fpRoomKind(room));
      if(fill&&opts.thumb&&typeof fill!=='string')fill=PAL.inkA(0.16);   // a hatch is too fine at 52 px
      if(fill){c.fillStyle=fill;c.fill();}
      if(ri===hiliteRoom){
        c.strokeStyle=PAL.cyan;c.lineWidth=2.5*u;c.setLineDash([]);c.stroke();
      }else if(showClipped&&room.clipped){
        c.strokeStyle=PAL.ink;c.lineWidth=1.25*u;c.setLineDash([3*u,2*u]);c.stroke();c.setLineDash([]);
      }else{
        c.strokeStyle=PAL.ink;c.lineWidth=(opts.thumb?0.5:0.75)*u;c.setLineDash([]);c.stroke();
      }
    });
    if(opts.hoverEdge&&hoveredRoom&&!dragState){
      const hr=rooms[hoveredRoom.roomIdx];
      if(hr&&hr.polygon){
        const poly=hr.polygon,n=poly.length;
        const axis=hoveredRoom.edgeAxis,cv=hoveredRoom.coordValue;
        c.strokeStyle=PAL.ink;c.lineWidth=2.5*u;c.setLineDash([]);
        for(let i=0;i<n;i++){
          const [px1,py1]=poly[i],[px2,py2]=poly[(i+1)%n];
          const match=axis==='h'?Math.abs((py1+py2)/2-cv)<1e-4:Math.abs((px1+px2)/2-cv)<1e-4;
          if(match){
            const [ax,ay]=t(poly[i]),[bx,by]=t(poly[(i+1)%n]);
            c.beginPath();c.moveTo(ax,ay);c.lineTo(bx,by);c.stroke();
          }
        }
      }
    }
    if(showBdry){
      c.beginPath();
      bdry.forEach((v,i)=>{const [cx,cy]=t([v[0],v[1]]);i===0?c.moveTo(cx,cy):c.lineTo(cx,cy);});
      c.closePath();
      c.strokeStyle=PAL.ink;c.lineWidth=1.25*u;c.setLineDash([]);c.stroke();
    }

    const ent=fp.entrance;
    if(ent&&ent.length===4){
      const [ex1,ey1]=t([ent[0],ent[1]]);
      const [ex2,ey2]=t([ent[2],ent[3]]);
      drawOpening(c,[Math.min(ex1,ex2),Math.min(ey1,ey2),Math.abs(ex2-ex1),Math.abs(ey2-ey1)],'door',u);
    }
    c.restore();
    if(opts.showTypeLabel??true)drawFPLabels(c,fp,W,H,rot,offset,mirror,{showCommon,dev:!!opts.dev});
  }

  function drawDoorsWindows(c,fp,W,H,rot=0,offset=[0,0],mirror=false,opts={}){
    if(!PAL||opts.thumb)PAL=readPalette();
    const showWin=opts.showWin??true;
    const showIntDoors=opts.showIntDoors??true;
    const u=fpUnit(opts,W);
    const t=fpTransform(fp,W,H,rot,offset,mirror,!!opts.thumb);
    const tb=([x1,y1,x2,y2])=>{
      const corners=[[x1,y1],[x2,y1],[x2,y2],[x1,y2]].map(t);
      const xs=corners.map((p)=>p[0]),ys=corners.map((p)=>p[1]);
      return [Math.min(...xs),Math.min(...ys),Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys)];
    };
    if(showWin)(fp.windows||[]).forEach((win)=>{
      if(!win.bbox||win.bbox.length!==4)return;
      drawOpening(c,tb(win.bbox),'window',u);
    });
    if(showIntDoors)(fp.doors||[]).forEach((door)=>{
      if(!door.bbox||door.bbox.length!==4)return;
      drawOpening(c,tb(door.bbox),'door',u);
    });
  }

  function drawGraph(c,fp,W,H,rot=0,offset=[0,0],mirror=false){
    const rooms=fp.rooms||[],edges=fp.edges||[];
    if(!rooms.length)return;
    const pad=0.07;
    const sc=Math.min(W,H)*(1-2*pad),ox=(W-sc)/2,oy=(H-sc)/2;
    const rotCen=(rot||mirror)?bdryCenter(fp.boundary||[]):null;
    const t=([x,y])=>{
      if(mirror)y=2*rotCen[1]-y;
      if(rot)[x,y]=rotatePtAround([x,y],rot,rotCen);
      return [(x+offset[0])*sc+ox,(y+offset[1])*sc+oy];
    };
    const roomCen={};
    rooms.forEach((room)=>{
      if(!room.polygon||room.polygon.length<3)return;
      const mx=room.polygon.reduce((sum,pt)=>sum+pt[0],0)/room.polygon.length;
      const my=room.polygon.reduce((sum,pt)=>sum+pt[1],0)/room.polygon.length;
      roomCen[room.id]=t([mx,my]);
    });
    const dashSeg=Math.max(4,W*0.025);
    edges.forEach((edge)=>{
      const a=roomCen[edge.u],b=roomCen[edge.v];
      if(!a||!b)return;
      c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);
      if(edge.connection===1){
        c.strokeStyle='rgba(15,15,15,0.85)';c.lineWidth=2;c.setLineDash([]);
      }else{
        c.strokeStyle='rgba(15,15,15,0.40)';c.lineWidth=1.5;c.setLineDash([dashSeg,dashSeg]);
      }
      c.stroke();c.setLineDash([]);
    });
    const nr=Math.max(3,W*0.016);
    rooms.forEach((room)=>{
      const pos=roomCen[room.id];
      if(!pos)return;
      const col=RCOLS[room.source_type??room.type]??'#ccc';
      c.beginPath();c.arc(pos[0],pos[1],nr,0,Math.PI*2);
      c.fillStyle=col;c.fill();
      c.strokeStyle='#222';c.lineWidth=1;c.stroke();
    });
  }

  // Topology-only view of a retrieved plan: room nodes at polygon centroids,
  // room<->room adjacency edges, and each room's connection to the boundary
  // (external/shared_wall/facing_corridor, from retrieval.room_edges) drawn
  // to the midpoint of the boundary edge it attaches to. Reuses drawFP/
  // drawGraph's coordinate transform and EDGE_TYPE_COLOURS. All lookups are
  // defensive — a malformed/missing field is skipped, never thrown.
  function drawTopologyGraph(c,fp,retrieval,W,H,rot=0,offset=[0,0],mirror=false,selectedNodeIds=[],targetBoundary=null,targetToCanvas=null,containScale=null,opts={}){
    const rooms=Array.isArray(fp?.rooms)?fp.rooms:[];
    const edges=Array.isArray(fp?.edges)?fp.edges:[];
    const bdry=Array.isArray(fp?.boundary)?fp.boundary:[];
    const roomEdges=(retrieval&&typeof retrieval.room_edges==='object'&&retrieval.room_edges)||{};
    if(!rooms.length&&!bdry.length)return;
    // Main-canvas mode: draw each room's connection to the INPUT boundary the
    // user drew (target_edge_index, via targetToCanvas=n2c) instead of the
    // retrieved plan's own boundary. Cards pass no target boundary and keep the
    // plan-relative connectors. n2c output and the node positions (t()) are both
    // logical-canvas px, so they compose.
    const useTarget=Array.isArray(targetBoundary)&&targetBoundary.length>=3&&typeof targetToCanvas==='function';
    // Ink overlay: the main canvas (useTarget) and the card thumbnails (opts.thumb: plan frame, scaled down).
    const inkMode=useTarget||!!opts.thumb;
    const prevZoom=curZoom;
    if(opts.thumb){PAL=readPalette();curZoom=52/W*THUMB_GRAPH_SCALE;}   // 200 px canvas shown at 52 px; widths follow

    // Flagged rooms = union of `rooms` across failing sensor checks (backend-
    // attached retrieval.flags). Defensive throughout: missing/malformed
    // flags just yields an empty set, never throws.
    const flaggedRooms=new Set();
    (Array.isArray(retrieval?.flags?.checks)?retrieval.flags.checks:[]).forEach((chk)=>{
      if(chk&&chk.ok===false&&Array.isArray(chk.rooms))chk.rooms.forEach((rid)=>flaggedRooms.add(String(rid)));
    });
    const pad=0.07;
    const sc=Math.min(W,H)*(1-2*pad),ox=(W-sc)/2,oy=(H-sc)/2;
    const cen=(rot||mirror)?bdryCenter(bdry):null;
    const t=opts.thumb?fpTransform(fp,W,H,rot,offset,mirror,true):([x,y])=>{
      if(mirror)y=2*cen[1]-y;
      if(rot)[x,y]=rotatePtAround([x,y],rot,cen);
      return [(x+offset[0])*sc+ox,(y+offset[1])*sc+oy];
    };
    // Thumbnail, graph only: a faint plan outline for context.
    if(opts.thumb&&opts.outline&&bdry.length>=3){
      c.save();c.beginPath();
      bdry.forEach((v,i)=>{const [x,y]=t(v);i?c.lineTo(x,y):c.moveTo(x,y);});
      c.closePath();c.setLineDash([]);c.lineWidth=0.5*W/52;c.strokeStyle=PAL.inkA(0.35);c.stroke();c.restore();
    }

    // Boundary edge -> type, where known (first connector referencing it wins).
    const bdryEdgeType={};
    Object.values(roomEdges).forEach((conns)=>{
      (Array.isArray(conns)?conns:[]).forEach((cn)=>{
        if(cn&&typeof cn.edge_index==='number'&&!(cn.edge_index in bdryEdgeType))
          bdryEdgeType[cn.edge_index]=cn.edge_type;
      });
    });

    // Boundary outline, faint, coloured by type where known — context for the graph.
    // Skipped in main-canvas (useTarget) mode: the drawn input boundary is already
    // rendered by the boundary overlay, so drawing the plan's own boundary too
    // would be misleading noise.
    if(!inkMode&&bdry.length>=2){
      const n=bdry.length;
      for(let i=0;i<n;i++){
        const a=bdry[i],b=bdry[(i+1)%n];
        if(!a||!b)continue;
        const [ax,ay]=t(a),[bx,by]=t(b);
        const ty2=bdryEdgeType[i];
        c.beginPath();c.moveTo(ax,ay);c.lineTo(bx,by);
        c.strokeStyle=ty2?(EDGE_TYPE_COLOURS[ty2]||'rgba(15,23,42,0.35)'):'rgba(15,23,42,0.25)';
        c.lineWidth=ty2?2.5:1;
        c.setLineDash(ty2?[]:[3,3]);
        c.stroke();
      }
      c.setLineDash([]);
    }

    // Room centroids, keyed by stringified id — room.id may be numeric while
    // retrieval.room_edges keys and plan.edges u/v are (or may be) strings.
    // Nodes use the SAME display transform t() as the room fills (drawFP), so a
    // node always sits on its room. In useTarget mode the caller passes a
    // contain-scale (about the boundary centre) that also scales the fill layer,
    // so nodes stay on their rooms while the whole plan shrinks inside the drawn
    // boundary. Boundary connectors below are NOT scaled — they touch the actual
    // target boundary.
    const scalePt=(p)=>containScale?[
      containScale.pivot[0]+containScale.s*(p[0]-containScale.pivot[0]),
      containScale.pivot[1]+containScale.s*(p[1]-containScale.pivot[1])]:p;
    const roomCen={};
    rooms.forEach((room)=>{
      if(!room||!Array.isArray(room.polygon)||room.polygon.length<3)return;
      const mx=room.polygon.reduce((s,p)=>s+p[0],0)/room.polygon.length;
      const my=room.polygon.reduce((s,p)=>s+p[1],0)/room.polygon.length;
      roomCen[String(room.id)]=useTarget?scalePt(t([mx,my])):t([mx,my]);
    });

    // Node graph (primary graph, attached by /retrieve): nodes at their own label
    // points. A room keeps one anchor node (its whole/primary node, else its
    // largest), and room ids stay the key for connectors, sensor flags and click
    // selection, so swap keeps working on rooms. Absent (legacy plan, sidecar off,
    // swapped plan) falls back to the room graph.
    const gNodes=Array.isArray(retrieval?.node_graph?.nodes)&&retrieval.node_graph.nodes.length?retrieval.node_graph.nodes:null;
    const gEdges=gNodes&&Array.isArray(retrieval.node_graph.edges)?retrieval.node_graph.edges:[];
    const toDisp=(p)=>useTarget?scalePt(t(p)):t(p);
    const nodeCen={},anchorIds=new Set();
    if(gNodes){
      gNodes.forEach((n)=>{if(Array.isArray(n?.pos))nodeCen[n.id]=toDisp(n.pos);});
      rooms.forEach((room)=>{
        const own=gNodes.filter((n)=>String(n?.room_id)===String(room?.id)&&nodeCen[n.id]);
        if(!own.length)return;
        const anchor=own.find((n)=>n.kind==='primary'||n.kind==='whole')
          ||own.reduce((a,b)=>((b.area_m2||0)>(a.area_m2||0)?b:a));
        anchorIds.add(anchor.id);
        roomCen[String(room.id)]=nodeCen[anchor.id];
      });
      // Split rooms: tint each block so the primary and the hallway arms read as
      // shapes. Whole rooms get no tint. (Main canvas draws the ink-only overlay instead.)
      const TINT={primary:['rgba(59,130,246,0.10)','rgba(59,130,246,0.55)'],circ:['rgba(245,158,11,0.28)','rgba(180,83,9,0.75)']};
      if(!inkMode)gNodes.forEach((n)=>{
        if(n?.kind==='whole'||!Array.isArray(n?.polygon))return;
        const [fill,stroke]=TINT[n.kind]||['rgba(100,116,139,0.18)','rgba(71,85,105,0.6)'];
        c.beginPath();
        n.polygon.forEach((ring)=>{
          if(!Array.isArray(ring)||ring.length<3)return;
          ring.forEach((p,i)=>{const [x,y]=toDisp(p);if(i)c.lineTo(x,y);else c.moveTo(x,y);});
          c.closePath();
        });
        c.fillStyle=fill;c.fill();
        c.strokeStyle=stroke;c.lineWidth=1;c.stroke();
      });
    }

    // Main canvas (useTarget): the ink-only overlay, same node and link styling as the generated plan.
    // Cards (no target boundary) keep the plan-relative drawing below.
    if(inkMode){
      const showLinks=opts.showLinks!==false,showContacts=!!opts.showContacts;
      const sel=new Set((selectedNodeIds||[]).map(String));
      const nodeRoom=(n)=>String(n?.room_id);
      let entryRoomId=null;
      if(gNodes&&retrieval.node_graph.entry_node!=null){
        const en=gNodes.find((n)=>n.id===retrieval.node_graph.entry_node);
        if(en)entryRoomId=nodeRoom(en);
      }
      const entryPos=gNodes?nodeCen[retrieval.node_graph.entry_node]:null;
      if(showContacts)Object.entries(roomEdges).forEach(([roomId,conns])=>{
        const pos=roomCen[String(roomId)];
        if(!pos)return;
        (Array.isArray(conns)?conns:[]).forEach((cn)=>{
          let tp=null;
          if(Array.isArray(cn?.target_point)&&cn.target_point.length===2)tp=targetToCanvas(cn.target_point[0],cn.target_point[1]);
          else if(typeof cn?.target_edge_index==='number'){
            const a=targetBoundary[cn.target_edge_index],b=targetBoundary[(cn.target_edge_index+1)%targetBoundary.length];
            if(a&&b)tp=targetToCanvas((a[0]+b[0])/2,(a[1]+b[1])/2);
          }
          if(!tp)return;
          const ei=cn.edge_index??cn.target_edge_index;
          if(String(roomId)===entryRoomId&&opts.entranceEdge!=null&&ei===opts.entranceEdge)return;   // the entrance link replaces it
          drawContact(c,pos,tp);
        });
      });
      const kindOf=(k)=>(k==='block'||k==='open')?2:k==='door'?1:0;
      if(showLinks){
        if(gNodes){
          [0,1,2].forEach((kind)=>gEdges.forEach((e)=>{
            if(kindOf(e?.kind)!==kind)return;
            const a=nodeCen[e?.a],b=nodeCen[e?.b];
            if(a&&b)graphLine(c,a,b,LINK_STYLE[kind].w,LINK_STYLE[kind].dash);
          }));
        }else{
          [0,1,2].forEach((kind)=>edges.forEach((e)=>{
            if(linkKind(e?.connection)!==kind)return;
            const a=roomCen[String(e?.u)],b=roomCen[String(e?.v)];
            if(a&&b)graphLine(c,a,b,LINK_STYLE[kind].w,LINK_STYLE[kind].dash);
          }));
        }
        if(entryPos&&Array.isArray(fp.entrance)&&fp.entrance.length===4){
          const [e1x,e1y]=toDisp([fp.entrance[0],fp.entrance[1]]),[e2x,e2y]=toDisp([fp.entrance[2],fp.entrance[3]]);
          drawEntryLink(c,[(e1x+e2x)/2,(e1y+e2y)/2],entryPos);
        }
      }
      const nodeList=gNodes?gNodes.filter((n)=>nodeCen[n.id]).map((n)=>({id:String(n.id),room:nodeRoom(n),pos:nodeCen[n.id],circ:n.kind==='circ'||String(n.id).includes('/circ')}))
        :rooms.filter((r)=>roomCen[String(r?.id)]).map((r)=>({id:String(r.id),room:String(r.id),pos:roomCen[String(r.id)],circ:String(r.id).includes('/circ')}));
      if(opts.thumb&&c.canvas)c.canvas.__graphNodes=nodeList.map((n)=>n.pos);   // test hook: node positions, canvas px
      nodeList.forEach((n)=>{
        drawGraphNode(c,n.pos,n.circ,{flagged:!opts.thumb&&flaggedRooms.has(n.room),selected:sel.has(n.room)||sel.has(n.id)});
      });
      const out={ nodes: roomCen, nr: 5/curZoom };
      curZoom=prevZoom;
      return out;
    }

    // Room <-> boundary connectors — drawn from the backend room_edges, which the
    // sensors ALSO consume, so a connector and a sensor can never disagree about
    // which edge a room fronts. room_edges is now raycast against the TARGET
    // boundary (each entry carries target_point, the exact hit); drawn only in
    // useTarget mode. Cards (no target boundary) show nodes + room-room edges
    // only — there is no plan-frame room<->boundary structure any more.
    let connectorCount=0,badConnectors=0;
    if(useTarget)Object.entries(roomEdges).forEach(([roomId,conns])=>{
      const pos=roomCen[String(roomId)];
      if(!pos)return;
      (Array.isArray(conns)?conns:[]).forEach((cn)=>{
        let mx,my;
        if(Array.isArray(cn?.target_point)&&cn.target_point.length===2){
          [mx,my]=targetToCanvas(cn.target_point[0],cn.target_point[1]);
        }else{
          const idx=cn&&cn.target_edge_index;
          if(typeof idx!=='number'){badConnectors++;return;}
          const a=targetBoundary[idx],b=targetBoundary[(idx+1)%targetBoundary.length];
          if(!a||!b){badConnectors++;return;}
          [mx,my]=targetToCanvas((a[0]+b[0])/2,(a[1]+b[1])/2);
        }
        connectorCount++;
        c.beginPath();c.moveTo(pos[0],pos[1]);c.lineTo(mx,my);
        c.strokeStyle=EDGE_TYPE_COLOURS[cn.edge_type]||'rgba(15,23,42,0.5)';
        c.lineWidth=1.5;c.setLineDash([2,2]);c.stroke();c.setLineDash([]);
      });
    });

    // Room <-> room adjacency edges, weighted by access: a DOOR between two
    // rooms (edge.connection===1) is the real access relationship the sensors
    // reason over, so it reads solid, dark and thick; a plain shared-wall
    // adjacency (no door) is drawn thin, light and dashed as a weaker relation.
    // Node mode replaces these with node edges: wall (thin, dashed), door (solid,
    // dark), open/block (solid, teal) -- open space between or within rooms.
    const NODE_EDGE_ORDER={wall:0,door:1,block:2,open:2};
    if(gNodes)[...gEdges].sort((p,q)=>(NODE_EDGE_ORDER[p?.kind]??0)-(NODE_EDGE_ORDER[q?.kind]??0)).forEach((e)=>{
      const a=nodeCen[e?.a],b=nodeCen[e?.b];
      if(!a||!b)return;
      const open=e.kind==='block'||e.kind==='open',door=e.kind==='door';
      c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);
      c.strokeStyle=open?'#0d9488':door?'rgba(15,15,15,0.85)':'rgba(15,15,15,0.28)';
      c.lineWidth=open||door?2.5:1;
      c.setLineDash(open||door?[]:[3,3]);
      c.stroke();
      c.setLineDash([]);
    });
    let drawnEdges=0;
    if(!gNodes)edges.forEach((edge)=>{
      const a=roomCen[String(edge?.u)],b=roomCen[String(edge?.v)];
      if(!a||!b)return;
      drawnEdges++;
      const door=edge?.connection===1;
      c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);
      c.strokeStyle=door?'rgba(15,15,15,0.85)':'rgba(15,15,15,0.28)';
      c.lineWidth=door?2.5:1;
      c.setLineDash(door?[]:[3,3]);
      c.stroke();
      c.setLineDash([]);
    });

    // Room nodes.
    const nr=Math.max(3,W*0.02);
    let drawnNodes=0;
    rooms.forEach((room)=>{
      const pos=roomCen[String(room?.id)];
      if(!pos)return;
      drawnNodes++;
      const st=room.source_type??room.type;
      const col=RCOLS[st]??'#ccc';
      c.beginPath();c.arc(pos[0],pos[1],nr,0,Math.PI*2);
      c.fillStyle=col;c.fill();
      c.strokeStyle='#222';c.lineWidth=1;c.stroke();
      if(flaggedRooms.has(String(room?.id))){
        c.beginPath();c.arc(pos[0],pos[1],nr+2.5,0,Math.PI*2);
        c.strokeStyle='#dc2626';c.lineWidth=2.5;c.stroke();
      }
      if(selectedNodeIds.includes(String(room?.id))){
        c.beginPath();c.arc(pos[0],pos[1],nr+4,0,Math.PI*2);
        c.strokeStyle='#2563eb';c.lineWidth=3;c.stroke();
      }
      c.save();
      c.font=`${Math.max(7,nr)}px sans-serif`;c.textAlign='center';c.textBaseline='middle';
      c.fillStyle='#111';c.fillText(ROOM_ABBR[st]??'?',pos[0],pos[1]);
      c.restore();
    });

    // Entrance link: the node the entrance opens onto, from the node graph.
    const entryPos=gNodes?nodeCen[retrieval.node_graph.entry_node]:null;
    if(entryPos&&Array.isArray(fp.entrance)&&fp.entrance.length===4){
      const [e1x,e1y]=toDisp([fp.entrance[0],fp.entrance[1]]),[e2x,e2y]=toDisp([fp.entrance[2],fp.entrance[3]]);
      c.beginPath();c.moveTo(entryPos[0],entryPos[1]);c.lineTo((e1x+e2x)/2,(e1y+e2y)/2);
      c.strokeStyle='#ea580c';c.lineWidth=2.5;c.setLineDash([]);c.stroke();
    }

    // Non-anchor nodes (hallway arms, storage, nooks): small squares, so they read
    // as parts of a room and not as rooms.
    if(gNodes){
      const NODE_ABBR={circ:'Hw',stor:'St',nook:'Nk'};
      const hs=nr*0.85;
      gNodes.forEach((n)=>{
        const pos=nodeCen[n?.id];
        if(!pos||anchorIds.has(n.id))return;
        c.fillStyle=n.kind==='circ'?'#fcd34d':'#e2e8f0';
        c.fillRect(pos[0]-hs,pos[1]-hs,hs*2,hs*2);
        c.strokeStyle='#222';c.lineWidth=1;c.strokeRect(pos[0]-hs,pos[1]-hs,hs*2,hs*2);
        c.save();
        c.font=`${Math.max(6,nr*0.85)}px sans-serif`;c.textAlign='center';c.textBaseline='middle';
        c.fillStyle='#111';c.fillText(NODE_ABBR[n.kind]??'·',pos[0],pos[1]);
        c.restore();
      });
    }

    // Entrance marker (optional). Skipped in useTarget mode: it would draw the
    // plan's OWN entrance via t(), out of frame with the target-placed nodes;
    // the drawn boundary's entrance is already shown by the boundary overlay.
    const ent=fp.entrance;
    if(!useTarget&&Array.isArray(ent)&&ent.length===4){
      const [ex1,ey1]=t([ent[0],ent[1]]);
      const [ex2,ey2]=t([ent[2],ent[3]]);
      c.beginPath();c.arc((ex1+ex2)/2,(ey1+ey2)/2,4,0,Math.PI*2);
      c.fillStyle='#f59e0b';c.strokeStyle='#fff';c.lineWidth=1.5;c.fill();c.stroke();
    }

    if(drawnNodes!==rooms.length)
      console.warn(`drawTopologyGraph: drew ${drawnNodes}/${rooms.length} room nodes (missing/invalid polygon)`);
    if(!gNodes&&drawnEdges!==edges.length)
      console.warn(`drawTopologyGraph: drew ${drawnEdges}/${edges.length} adjacency edges (unresolved room id)`);
    if(badConnectors)
      console.warn(`drawTopologyGraph: ${badConnectors}/${connectorCount+badConnectors} room_edges connector(s) had an invalid/out-of-range edge_index`);
    return { nodes: roomCen, nr };
  }

  // Draw the fitted layout graph: mapped nodes inside the target boundary
  // with edges showing the adjacency relationships from the retrieved plan.
  // graph = { nodes: [{id, label, sourceType, mappedPos}], edges: [{u,v,connection}] }
  function drawFitGraph(c,graph){
    const{nodes,edges}=graph;
    const nodeMap={};
    nodes.forEach(n=>{nodeMap[n.id]=n;});

    // Edges first (below nodes)
    edges.forEach(e=>{
      const a=nodeMap[e.u],b=nodeMap[e.v];
      if(!a||!b)return;
      const[ax,ay]=n2c(a.mappedPos[0],a.mappedPos[1]);
      const[bx,by]=n2c(b.mappedPos[0],b.mappedPos[1]);
      c.beginPath();c.moveTo(ax,ay);c.lineTo(bx,by);
      if(e.connection===1){
        c.strokeStyle='rgba(15,15,20,0.80)';c.lineWidth=2;c.setLineDash([]);
      }else{
        c.strokeStyle='rgba(15,15,20,0.35)';c.lineWidth=1.5;c.setLineDash([6,4]);
      }
      c.stroke();c.setLineDash([]);
    });

    // Nodes
    const nr=12;
    nodes.forEach(n=>{
      const[cx,cy]=n2c(n.mappedPos[0],n.mappedPos[1]);
      const col=RCOLS[n.sourceType]??'#ccc';
      if(n.isEntrance){
        // Square: signals this node is a boundary anchor, not a free-floating room
        c.beginPath();c.rect(cx-nr,cy-nr,nr*2,nr*2);
        c.fillStyle=col;c.fill();
        c.strokeStyle='#1e293b';c.lineWidth=2.5;c.stroke();
      }else{
        c.beginPath();c.arc(cx,cy,nr,0,Math.PI*2);
        c.fillStyle=col;c.fill();
        c.strokeStyle='#1e293b';c.lineWidth=2;c.stroke();
      }
      // Label below node
      c.font=`bold 9px monospace`;
      c.textAlign='center';
      c.textBaseline='top';
      c.fillStyle='#1e293b';
      const lbl=(n.label||n.id).replace('Room','').replace('room','').trim();
      c.fillText(lbl,cx,cy+nr+3);
    });
    c.textBaseline='alphabetic';
  }

  function drawDisplacementArrows(c,arrows,fpBdry,rot,offset,mirror){
    if(!arrows.length)return;
    c.save();
    arrows.forEach(({from,to})=>{
      const [fx,fy]=planToCanvas(from[0],from[1],fpBdry,rot,offset,mirror);
      const [tx,ty]=planToCanvas(to[0],to[1],fpBdry,rot,offset,mirror);
      const dx=tx-fx,dy=ty-fy,len=Math.hypot(dx,dy);
      if(len<1)return;
      const ux=dx/len,uy=dy/len;
      const HEAD=10,WING=5;
      c.beginPath();c.moveTo(fx,fy);c.lineTo(tx,ty);
      c.strokeStyle=PAL.cyan;c.lineWidth=2;c.setLineDash([4,3]);c.stroke();c.setLineDash([]);
      c.beginPath();
      c.moveTo(tx,ty);
      c.lineTo(tx-HEAD*ux+WING*uy,ty-HEAD*uy-WING*ux);
      c.lineTo(tx-HEAD*ux-WING*uy,ty-HEAD*uy+WING*ux);
      c.closePath();
      c.fillStyle=PAL.cyan;c.fill();
      c.beginPath();c.arc(fx,fy,3,0,Math.PI*2);
      c.fillStyle=PAL.cyan;c.fill();
    });
    c.restore();
  }

  function drawFitHighlights(c,fp,W,H,rot=0,offset=[0,0],mirror=false){
    const rooms=fp.rooms||[];
    if(!rooms.some((room)=>room.fit_offset))return;
    const pad=0.07;
    const sc=Math.min(W,H)*(1-2*pad),ox=(W-sc)/2,oy=(H-sc)/2;
    const cen=(rot||mirror)?bdryCenter(fp.boundary||[]):null;
    const t=([x,y])=>{
      // y-flip, not x-flip — matches geo_ent_num_retrieval.retrieve()'s
      // actual mirror convention (conj() = angle negation). See 2026-08-11.
      if(mirror)y=2*cen[1]-y;
      if(rot)[x,y]=rotatePtAround([x,y],rot,cen);
      return [(x+offset[0])*sc+ox,(y+offset[1])*sc+oy];
    };
    rooms.forEach((room)=>{
      if(!room.fit_offset||!room.polygon||room.polygon.length<3)return;
      c.beginPath();
      room.polygon.forEach((pt,i)=>{const [cx,cy]=t(pt);i===0?c.moveTo(cx,cy):c.lineTo(cx,cy);});
      c.closePath();
      c.strokeStyle=PAL.cyan;
      c.lineWidth=2;c.setLineDash([4,2]);c.stroke();c.setLineDash([]);
    });
  }

  return {
    drawDoorsWindows,
    drawFP,
    drawGraph,
    drawTopologyGraph,
    renderFloorPlate,
    render,
    updateCursor,
    getGraphNodes: () => lastGraphNodes,
    getPlateTransform: () => lastPlateT,
    getMeasureTargets,
    getMeasureText: () => lastMeasureText,
  };
}