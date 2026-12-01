"""Nested split workspace. Vue/NiceGUI retain ownership of every panel node."""
from contextlib import contextmanager
from nicegui import ui


def install_dock(workspace="runs"):
    if workspace not in {"runs", "recipes", "timing"}:
        raise ValueError("Unknown docking workspace")
    ui.add_head_html("""
<style>
.studio-dock {position:relative;width:100%;min-width:0;min-height:320px;
  height:65vh;box-sizing:border-box;overflow:hidden;isolation:isolate}
.studio-dock-panel {position:absolute;min-width:0;min-height:0;overflow:hidden;
  display:flex;flex-direction:column;gap:0;border:1px solid #303947;border-radius:8px;
  background:#181f2a;box-sizing:border-box;container-type:inline-size}
.studio-dock-panel[hidden]{display:none!important}
.studio-dock-panel>.studio-panel {flex:1 1 0;min-height:0;width:100%;min-width:0;
  max-width:100%;overflow:auto;border:0!important;border-radius:0!important;padding:10px!important}
.studio-dock-header {flex:0 0 33px;background:#202837;border-bottom:1px solid #303947;
  padding:3px 8px;width:100%;box-sizing:border-box}
.studio-dock-handle {cursor:grab;user-select:none;touch-action:none;min-width:0;flex:1;overflow:hidden}
.studio-dock-handle .q-label,.studio-dock-handle>div {overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.studio-dock-handle:active {cursor:grabbing}
.studio-dock-layer {position:absolute;inset:0;z-index:3;pointer-events:none}
.studio-dock-split {position:absolute;pointer-events:auto;touch-action:none;
  background:transparent;transition:background-color .12s;z-index:4}
.studio-dock-split[data-axis=x]{cursor:col-resize}
.studio-dock-split[data-axis=y]{cursor:row-resize}
.studio-dock-split:hover,.studio-dock-split:focus,.studio-dock-split.active{background:#7188ff;outline:none}
.studio-dock-preview {position:absolute;pointer-events:none;background:#5471ef45;
  outline:2px solid #8193ff;outline-offset:-2px;z-index:5;border-radius:5px}
.studio-dock-dragging {user-select:none}
.studio-dock-dragging iframe {pointer-events:none}
.studio-dock-panel .q-field {max-width:100%}
.studio-dock-panel .q-card {box-sizing:border-box}
.studio-dock-panel .q-chip {max-width:100%}
.studio-dock-panel .q-chip__content {overflow:hidden;text-overflow:ellipsis}
.studio-dock-console-card {display:flex;flex-direction:column;gap:8px;overflow:hidden!important}
.studio-dock-console {flex:1 1 0;min-height:70px;width:100%;overflow:auto;
  background:#0d1118;border-radius:6px;padding:10px;box-sizing:border-box}
.studio-chart-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));
  grid-auto-rows:minmax(210px,1fr);gap:8px;width:100%;flex:1 0 auto;min-height:0}
.studio-chart-grid>* {min-width:0;max-width:100%;height:100%;min-height:210px}
.studio-dock-metrics-card {display:flex;flex-direction:column;gap:8px}
</style>
<script>
(() => {
 const workspace='__WORKSPACE__';
 const key=workspace==='runs'?'legged-studio-dock-v2':workspace==='timing'?'legged-studio-timing-dock-v1':'legged-studio-recipes-dock-v1', oldKey='legged-studio-dock-v1', gap=7;
 const root=()=>document.querySelector('.studio-dock');
 const layer=()=>root()?.querySelector(':scope > .studio-dock-layer');
 const allPanels=()=>Array.from(root()?.children||[]).filter(e=>e.matches('.studio-dock-panel'));
 const panels=()=>allPanels().filter(e=>!e.hidden);
 const leaf=id=>({id}), split=(axis,ratio,a,b)=>({axis,ratio,a,b});
 function columns(list){
   if(!list.length)return null;
   if(list.length===1)return leaf(list[0]);
   return split('x',1/list.length,leaf(list[0]),columns(list.slice(1)));
 }
 const defaultTree=()=>workspace==='timing'?split('x',.64,split('y',.57,leaf('pipeline'),leaf('timeline')),leaf('metrics')):workspace==='recipes'?columns(panels().map(e=>e.dataset.dockKey)):split('x',.20,
   leaf('results'),
   split('x',.6875,leaf('metrics'),leaf('console')));
 const read=k=>{try{return JSON.parse(localStorage.getItem(k)||'null')}catch(_){return null}};
 const old=workspace==='runs'?(read(oldKey)||{}):{};
 let state=read(key)||{tree:defaultTree(),extras:old.extras||[],settings:old.settings||{}};
 let tree=state.tree, observer, mutation, observedRoot, raf=0, dragging=null, resizing=null, preview=null;
 let rects=new Map(), splitterRects=new Map(), plotResize=0;
 const save=()=>{state.tree=tree;try{localStorage.setItem(key,JSON.stringify(state))}catch(_){}};
 const ids=t=>!t?[]:t.id?[t.id]:[...ids(t.a),...ids(t.b)];
 const valid=(t,seen=new Set(),depth=0)=>{
   if(!t||depth>24)return false;
   if(typeof t.id==='string'){if(seen.has(t.id))return false;seen.add(t.id);return true}
   return ['x','y'].includes(t.axis)&&Number.isFinite(t.ratio)&&valid(t.a,seen,depth+1)&&valid(t.b,seen,depth+1);
 };
 if(!valid(tree))tree=defaultTree();
 function remove(t,id){
   if(!t||t.id===id)return null;
   if(t.id)return t;
   const a=remove(t.a,id),b=remove(t.b,id);
   return !a?b:!b?a:{...t,a,b};
 }
 function replace(t,id,value){
   if(!t)return t;
   if(t.id)return t.id===id?value:t;
   return {...t,a:replace(t.a,id,value),b:replace(t.b,id,value)};
 }
 function find(t,id){return t?.id===id?t:t?.id||!t?null:find(t.a,id)||find(t.b,id)}
 function at(path){let t=tree;for(const p of path)t=t?.[p];return t}
 function reconcile(){
   const actual=panels().map(e=>e.dataset.dockKey);
   // Keep expected extras while NiceGUI restores them asynchronously.
   const expected=new Set([...actual,...(state.extras||[])]);
   for(const id of ids(tree))if(!expected.has(id))tree=remove(tree,id);
   for(const id of actual)if(!ids(tree).includes(id)){
     if(workspace==='recipes'){
       const n=ids(tree).length;
       tree=tree?split('x',n/(n+1),tree,leaf(id)):leaf(id);
       continue;
     }
     const anchor=ids(tree).includes('metrics')?'metrics':ids(tree)[0];
     tree=anchor?replace(tree,anchor,split('y',.58,leaf(anchor),leaf(id))):leaf(id);
   }
 }
 function minimum(t,axis){
   if(!t)return 0;
   if(t.id)return axis==='x'?(workspace==='recipes'?300:185):100;
   const a=minimum(t.a,axis), b=minimum(t.b,axis);
   return t.axis===axis?a+b+gap:Math.max(a,b);
 }
 function bounds(t,length){
   const usable=Math.max(1,length-gap);
   const a=minimum(t.a,t.axis),b=minimum(t.b,t.axis);
   const scale=Math.min(1,usable/Math.max(1,a+b));
   return [a*scale/usable,1-b*scale/usable];
 }
 function clamp(v,lo,hi){return Math.max(lo,Math.min(hi,v))}
 function box(e,r){Object.assign(e.style,{left:r.x+'px',top:r.y+'px',width:Math.max(0,r.w)+'px',height:Math.max(0,r.h)+'px'})}
 function workspaceHeight(){
   const el=root();if(!el)return;
   const footer=document.querySelector('.studio-footer');
   const bottom=Math.min(window.innerHeight,footer?.getBoundingClientRect().top||window.innerHeight);
   const desired=Math.max(320,Math.floor(bottom-el.getBoundingClientRect().top-8));
   if(el.style.height!==desired+'px')el.style.height=desired+'px';
 }
 function layout(t,r,path,map){
   if(!t)return;
   if(t.id){rects.set(t.id,r);const el=map.get(t.id);if(el)box(el,r);return}
   const horizontal=t.axis==='x',length=horizontal?r.w:r.h;
   const [lo,hi]=bounds(t,length);
   const first=Math.max(0,Math.round((length-gap)*clamp(t.ratio,lo,hi)));
   const a=horizontal?{...r,w:first}:{...r,h:first};
   const bar=horizontal?{x:r.x+first,y:r.y,w:gap,h:r.h}:{x:r.x,y:r.y+first,w:r.w,h:gap};
   const b=horizontal?{x:r.x+first+gap,y:r.y,w:r.w-first-gap,h:r.h}:
     {x:r.x,y:r.y+first+gap,w:r.w,h:r.h-first-gap};
   splitterRects.set(path,{bar,parent:r,axis:t.axis,lo,hi});
   layout(t.a,a,path+'a',map);layout(t.b,b,path+'b',map);
 }
 function renderSplitters(){
   const l=layer();if(!l)return;
   const existing=new Map(Array.from(l.querySelectorAll('.studio-dock-split')).map(e=>[e.dataset.path,e]));
   for(const [path,r] of splitterRects){
     let el=existing.get(path);
     if(!el){
       el=document.createElement('div');el.className='studio-dock-split';el.dataset.path=path;
       el.tabIndex=0;el.setAttribute('role','separator');el.title='Arrastra para redimensionar';
       l.appendChild(el);
     }
     existing.delete(path);el.dataset.axis=r.axis;
     el.setAttribute('aria-orientation',r.axis==='x'?'vertical':'horizontal');
     box(el,r.bar);el.classList.toggle('active',resizing?.path===path);
   }
   existing.forEach(e=>e.remove());
 }
 function apply(){
   const el=root();if(!el||!layer())return;
   if(workspace==='timing')for(const p of allPanels())p.hidden=(state.hidden||[]).includes(p.dataset.dockKey);
   workspaceHeight();reconcile();
   rects=new Map();splitterRects=new Map();
   const map=new Map(panels().map(e=>[e.dataset.dockKey,e]));
   // A single recipe should retain the same visual width as one of two
   // recipes on a wide desktop. Leave the other half available for opening
   // a second recipe; narrow windows still use all the available width.
   const singleRecipe=workspace==='recipes'&&map.size===1;
   const width=singleRecipe&&el.clientWidth>=1000?Math.floor((el.clientWidth-gap)/2):el.clientWidth;
   layout(tree,{x:0,y:0,w:width,h:el.clientHeight},'',map);
   renderSplitters();
   window.leggedCharts?.apply();
   if(workspace==='timing'){clearTimeout(plotResize);plotResize=setTimeout(()=>{if(root())for(const el of root().querySelectorAll('.js-plotly-plot'))if(el.offsetWidth&&el.offsetHeight)window.Plotly?.Plots.resize(el)},90)}
 }
 function schedule(){if(!raf)raf=requestAnimationFrame(()=>{raf=0;apply()})}
 function init(){
   const el=root();
   if(el&&el!==observedRoot){
     observer?.disconnect();mutation?.disconnect();
     observer=new ResizeObserver(schedule);observer.observe(el);
     mutation=new MutationObserver(schedule);mutation.observe(el,{childList:true});
     observedRoot=el;
     window.addEventListener('resize',schedule);
   }
   apply();
   return {extras:state.extras||[],settings:state.settings||{}};
 }
 function extras(list){state.extras=list;reconcile();save();schedule()}
 function settings(id,value){state.settings=state.settings||{};state.settings[id]=value;save()}
 function forget(id){tree=remove(tree,id);state.extras=(state.extras||[]).filter(k=>k!==id);if(state.settings)delete state.settings[id];window.leggedCharts?.forget(id);save();schedule()}
 function toggle(id,visible){
   if(workspace!=='timing')return;
   const hidden=new Set(state.hidden||[]);
   if(visible)hidden.delete(id);else if(hidden.size<allPanels().length-1)hidden.add(id);
   state.hidden=[...hidden];apply();save();schedule();
   window.dispatchEvent(new Event('resize'));
 }
 function reset(){state.hidden=[];if(workspace==='timing')allPanels().forEach(p=>p.hidden=false);tree=defaultTree();reconcile();save();schedule();window.dispatchEvent(new Event('resize'))}
 function detach(){clearTimeout(plotResize);observer?.disconnect();mutation?.disconnect();observedRoot=null;dragging=null;resizing=null;preview=null;window.removeEventListener('resize',schedule)}
 function setRatio(path,ratio){
   const t=at(path),r=splitterRects.get(path);if(!t||!r)return;
   t.ratio=clamp(ratio,r.lo,r.hi);schedule();
 }
 function position(e){const r=root().getBoundingClientRect();return {x:e.clientX-r.left,y:e.clientY-r.top}}
 function targetAt(p,source){
   const el=root();if(!el||p.x<0||p.y<0||p.x>el.clientWidth||p.y>el.clientHeight)return null;
   // Workspace border zones allow docking to the entire layout.
   const outer=Math.min(22,el.clientWidth*.025,el.clientHeight*.035);
   const edges=[['left',p.x],['right',el.clientWidth-p.x],['top',p.y],['bottom',el.clientHeight-p.y]].sort((a,b)=>a[1]-b[1]);
   if(edges[0][1]<outer&&ids(tree).length>1)return {id:null,side:edges[0][0],r:{x:0,y:0,w:el.clientWidth,h:el.clientHeight}};
   for(const [id,r] of rects){
     if(id===source||p.x<r.x||p.y<r.y||p.x>r.x+r.w||p.y>r.y+r.h)continue;
     const x=(p.x-r.x)/Math.max(1,r.w), y=(p.y-r.y)/Math.max(1,r.h);
     const sides=[['left',x],['right',1-x],['top',y],['bottom',1-y]].sort((a,b)=>a[1]-b[1]);
     return {id,side:sides[0][1]<.28?sides[0][0]:'center',r};
   }
   return null;
 }
 function showPreview(target){
   if(!target){preview?.remove();preview=null;return}
   if(!preview){preview=document.createElement('div');preview.className='studio-dock-preview';layer().appendChild(preview)}
   const r={...target.r};
   if(target.side==='left')r.w*=.5;
   if(target.side==='right'){r.x+=r.w*.5;r.w*=.5}
   if(target.side==='top')r.h*=.5;
   if(target.side==='bottom'){r.y+=r.h*.5;r.h*=.5}
   box(preview,r);
 }
 function swap(t,a,b){
   if(!t)return t;
   if(t.id)return leaf(t.id===a?b:t.id===b?a:t.id);
   return {...t,a:swap(t.a,a,b),b:swap(t.b,a,b)};
 }
 function dock(source,target){
   if(!target||source===target.id)return;
   if(target.side==='center'&&target.id){tree=swap(tree,source,target.id)}
   else{
     const rest=remove(tree,source), dest=target.id?find(rest,target.id):rest;
     if(!dest)return;
     const axis=['left','right'].includes(target.side)?'x':'y';
     const first=['left','top'].includes(target.side);
     const next=split(axis,.5,first?leaf(source):dest,first?dest:leaf(source));
     tree=target.id?replace(rest,target.id,next):next;
   }
   save();schedule();
 }
 function finish(e,cancel=false){
   if(resizing){resizing=null;save();schedule()}
   if(dragging){
     if(root()&&!cancel&&dragging.active)dock(dragging.id,targetAt(position(e),dragging.id));
     dragging=null;showPreview(null);
   }
   root()?.classList.remove('studio-dock-dragging');
 }
 document.addEventListener('pointerdown',e=>{
   if(e.button!==0)return;
   const bar=e.target.closest?.('.studio-dock-split');
   const handle=e.target.closest?.('.studio-dock-handle');
   if(bar&&root()?.contains(bar)){
     resizing={path:bar.dataset.path};bar.setPointerCapture(e.pointerId);
     root().classList.add('studio-dock-dragging');e.preventDefault();schedule();
   }else if(handle&&root()?.contains(handle)){
     dragging={id:handle.closest('.studio-dock-panel').dataset.dockKey,start:position(e),active:false};
     handle.setPointerCapture(e.pointerId);e.preventDefault();
   }
 });
 document.addEventListener('pointermove',e=>{
   if(!resizing&&!dragging)return;
   if(!root()){dragging=null;resizing=null;return}
   const p=position(e);
   if(resizing){
     const r=splitterRects.get(resizing.path);if(!r)return;
     const x=r.axis==='x'?(p.x-r.parent.x-gap/2)/(r.parent.w-gap):(p.y-r.parent.y-gap/2)/(r.parent.h-gap);
     setRatio(resizing.path,x);e.preventDefault();
   }else{
     if(!dragging.active&&Math.hypot(p.x-dragging.start.x,p.y-dragging.start.y)>5){
       dragging.active=true;root().classList.add('studio-dock-dragging');
     }
     if(dragging.active)showPreview(targetAt(p,dragging.id));
   }
 });
 document.addEventListener('pointerup',e=>finish(e));
 document.addEventListener('pointercancel',e=>finish(e,true));
 document.addEventListener('keydown',e=>{
   const bar=e.target.closest?.('.studio-dock-split');if(!bar)return;
   const t=at(bar.dataset.path);
   const negative=t?.axis==='x'?'ArrowLeft':'ArrowUp',positive=t?.axis==='x'?'ArrowRight':'ArrowDown';
   if(e.key===negative||e.key===positive){setRatio(bar.dataset.path,t.ratio+(e.key===negative?-.03:.03));save();e.preventDefault()}
 });
 window.leggedDock={init,apply:schedule,extras,settings,forget,reset,toggle,detach};
})();
</script>
""".replace("__WORKSPACE__", workspace))


@contextmanager
def dock_panel(key: str, title: str, *, remove=None):
    with ui.element("section").classes("studio-dock-panel").props(f'data-dock-key="{key}"') as panel:
        with ui.row().classes("studio-dock-header items-center no-wrap gap-1"):
            with ui.row().classes("studio-dock-handle items-center no-wrap gap-2"):
                ui.icon("drag_indicator", size="18px").classes("studio-muted")
                ui.label(title).classes("text-weight-medium text-caption")
            if remove is not None:
                with ui.button(icon="close", on_click=remove).props("flat dense size=sm"):
                    ui.tooltip("Cerrar panel")
        yield panel
