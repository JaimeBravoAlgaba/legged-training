"""Responsive Plotly cards with independent browser-local ordering."""
import shlex
from nicegui import ui

RUN_COLORS = ("#8193ff", "#ed9864", "#50c9a7", "#ce8fe8", "#e4c66a",
              "#6fc5e4", "#e37a98", "#a7ba77")


def install_chart_layout():
    ui.add_head_html("""
<style>
.studio-chart-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr));
  grid-auto-rows:auto;gap:8px;width:100%;align-items:start;flex:0 0 auto;min-height:0}
.studio-chart-grid>* {min-width:0;max-width:100%;height:auto;min-height:0}
.studio-chart-grid>.studio-chart-card {display:flex;flex-direction:column;gap:0;width:100%;
  min-width:0;overflow:hidden;border:1px solid #303947;border-radius:7px;
  background:#181f2a;box-sizing:border-box;height:clamp(220px,28vh,340px)}
.studio-chart-card[data-wide=true] {grid-column:1/-1}
.studio-chart-header {display:flex;align-items:center;gap:6px;flex:0 0 28px;
  min-width:0;width:100%;padding:0 7px;border-bottom:1px solid #303947;color:#d5deed;background:#202837}
.studio-chart-handle {cursor:grab;touch-action:none;user-select:none;flex:1;min-width:0;overflow:hidden}
.studio-chart-handle:active {cursor:grabbing}
.studio-chart-handle .q-label,.studio-chart-handle>div {min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.studio-chart-body {width:100%;flex:1 1 0;min-height:0;min-width:0;overflow:hidden}
.studio-chart-card .js-plotly-plot {max-width:100%}
.studio-chart-card.studio-chart-source {opacity:.48}
.studio-chart-card.studio-chart-target {outline:2px solid #8193ff;outline-offset:-2px}
.studio-chart-key {display:flex;align-items:center;flex-wrap:wrap;gap:5px 12px;width:100%;min-width:0}
.studio-chart-key:empty {display:none}
.studio-chart-key-item {max-width:100%;min-width:0;gap:5px!important}
.studio-chart-key-item .q-label {overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:100%}
.studio-chart-key-dot {height:8px;width:8px;flex:0 0 8px;border-radius:50%}
</style>
<script>
(() => {
 const storage='legged-studio-chart-layout-v1';
 let state={};try{state=JSON.parse(localStorage.getItem(storage)||'{}')||{}}catch(_){}
 const persist=()=>{try{localStorage.setItem(storage,JSON.stringify(state))}catch(_){}};
 const grids=()=>Array.from(document.querySelectorAll('.studio-chart-grid'));
 const cards=g=>Array.from(g.children).filter(e=>e.matches('.studio-chart-card'));
 const key=g=>g.closest('.studio-dock-panel')?.dataset.dockKey;
 const tag=e=>e.dataset.metric;
 const states=g=>state[key(g)]||(state[key(g)]={order:[],wide:[]});
 const observed=new WeakSet(), observedPlots=new WeakSet();
 let active=null, resizeTimer=0;
 function resizePlots(){
   clearTimeout(resizeTimer);
   resizeTimer=setTimeout(()=>window.dispatchEvent(new Event('resize')),80);
 }
 const ro=new ResizeObserver(resizePlots);
 function ordered(g){
   const order=states(g).order||[];
   return cards(g).sort((a,b)=>{
     const i=order.indexOf(tag(a)),j=order.indexOf(tag(b));
     return (i<0?1e6:i)-(j<0?1e6:j);
   });
 }
 function applyGrid(g){
   const s=states(g);
   ordered(g).forEach((e,i)=>{
     e.style.order=String(i);
     e.dataset.wide=String((s.wide||[]).includes(tag(e)));
     if(!observedPlots.has(e)){observedPlots.add(e);ro.observe(e)}
   });
 }
 function apply(){
   for(const g of grids()){
     if(!observed.has(g)){
       observed.add(g);
       new MutationObserver(()=>applyGrid(g)).observe(g,{childList:true});
     }
     applyGrid(g);
   }
 }
 function targetAt(g,x,y,source){
   return cards(g).find(e=>{
     if(e===source)return false;
     const r=e.getBoundingClientRect();
     return x>=r.left&&x<=r.right&&y>=r.top&&y<=r.bottom;
   });
 }
 function clear(){
   if(!active)return;
   active.source.classList.remove('studio-chart-source');
   cards(active.grid).forEach(e=>e.classList.remove('studio-chart-target'));
   active=null;
 }
 document.addEventListener('pointerdown',e=>{
   if(e.button!==0)return;
   const handle=e.target.closest?.('.studio-chart-handle');
   if(!handle)return;
   const source=handle.closest('.studio-chart-card'),grid=source?.closest('.studio-chart-grid');
   if(!grid)return;
   active={grid,source,x:e.clientX,y:e.clientY,moved:false};
   handle.setPointerCapture(e.pointerId);e.preventDefault();
 });
 document.addEventListener('pointermove',e=>{
   if(!active)return;
   if(!active.moved&&Math.hypot(e.clientX-active.x,e.clientY-active.y)>5){
     active.moved=true;active.source.classList.add('studio-chart-source');
   }
   if(!active.moved)return;
   const dest=targetAt(active.grid,e.clientX,e.clientY,active.source);
   cards(active.grid).forEach(c=>c.classList.toggle('studio-chart-target',c===dest));
 });
 document.addEventListener('pointerup',e=>{
   if(!active)return;
   const {grid,source,moved}=active;
   const dest=moved?targetAt(grid,e.clientX,e.clientY,source):null;
   if(dest){
     const list=ordered(grid),a=list.indexOf(source),b=list.indexOf(dest);
     list.splice(a,1);list.splice(b,0,source);
     const s=states(grid),visible=list.map(tag);
     s.order=[...visible,...(s.order||[]).filter(t=>!visible.includes(t))];
     persist();applyGrid(grid);
   }
   clear();
 });
 document.addEventListener('pointercancel',clear);
 document.addEventListener('click',e=>{
   const control=e.target.closest?.('.studio-chart-width');
   if(!control)return;
   const card=control.closest('.studio-chart-card'),grid=card?.closest('.studio-chart-grid');
   if(!grid)return;
   const s=states(grid),id=tag(card),wide=new Set(s.wide||[]);
   if(wide.has(id))wide.delete(id);else wide.add(id);
   s.wide=[...wide];persist();applyGrid(grid);resizePlots();
 });
 window.leggedCharts={apply,forget:id=>{delete state[id];persist()}};
})();
</script>
""")


def chart_card(tag: str, figure, *, on_remove=None):
    with ui.element("section").classes("studio-chart-card").props("data-metric=" + shlex.quote(tag)) as card:
        with ui.row().classes("studio-chart-header no-wrap"):
            with ui.row().classes("studio-chart-handle items-center no-wrap gap-1"):
                ui.icon("drag_indicator", size="16px").classes("studio-muted")
                ui.label(tag).classes("text-caption")
                ui.tooltip(tag)
            with ui.button(icon="width_full").classes("studio-chart-width").props("flat dense size=sm"):
                ui.tooltip("Alternar ancho completo")
            if on_remove is not None:
                ui.button(icon="close",on_click=on_remove).classes("studio-chart-remove").props('flat dense size=sm aria-label="Quitar métrica"').tooltip("Quitar métrica del panel")
        plot = ui.plotly(figure).classes("studio-chart-body").style("width:100%;height:100%;min-height:0")
    return card, plot
