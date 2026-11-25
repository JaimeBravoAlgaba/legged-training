"""Responsive browser-local docking grid; no extra JavaScript dependencies."""
from contextlib import contextmanager
from nicegui import ui


def install_dock():
    ui.add_head_html("""
<style>
.studio-dock {display:grid;grid-template-columns:repeat(12,minmax(0,1fr));
  gap:12px;align-items:start;width:100%;padding:0 12px 20px;box-sizing:border-box}
.studio-dock-panel {grid-column:span var(--dock-span,6);min-width:0;max-width:100%;
  display:flex;flex-direction:column;gap:0;container-type:inline-size}
.studio-dock-panel>.studio-panel {width:100%;min-width:0;max-width:100%;border-radius:0 0 10px 10px!important}
.studio-dock-header {background:#202837;border:1px solid #303947;border-bottom:0;
  border-radius:10px 10px 0 0;padding:4px 8px;min-height:32px;width:100%;box-sizing:border-box}
.studio-dock-handle {cursor:grab;user-select:none;min-width:0;flex:1}
.studio-dock-handle:active {cursor:grabbing}
.studio-dock-over {outline:2px solid #8193ff;outline-offset:2px}
.studio-chart-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr));gap:8px;width:100%}
.studio-chart-grid>* {min-width:0;max-width:100%}
@media(max-width:1100px){.studio-dock-panel {grid-column:span min(12,max(6,var(--dock-span,6)))}}
@media(max-width:750px){.studio-dock-panel {grid-column:1/-1}}
</style>
<script>
(() => {
 const storageKey = 'legged-studio-dock-v1';
 const root = () => document.querySelector('.studio-dock');
 const nodes = () => Array.from(root()?.children || []).filter(e=>e.matches('.studio-dock-panel'));
 const load = () => { try { return JSON.parse(localStorage.getItem(storageKey)||'{}') || {}; } catch(_) { return {}; } };
 let state = load(), dragged = null, observer = null;
 const persist = () => { try { localStorage.setItem(storageKey,JSON.stringify(state)); } catch(_) {} };
 const key = e => e.dataset.dockKey;
 function ordered() {
   const list = nodes();
   const order = Array.isArray(state.order) ? state.order : ['history','status','metrics','console','results'];
   return list.sort((a,b)=>{
     const i=order.indexOf(key(a)), j=order.indexOf(key(b));
     return (i<0?10000:i)-(j<0?10000:j);
   });
 }
 function apply() {
   ordered().forEach((e,i)=>{
     const span=Number(state.spans?.[key(e)] || e.dataset.dockSpan || 6);
     e.style.order=String(i);
     e.style.setProperty('--dock-span',String(Math.max(3,Math.min(12,span||6))));
   });
   requestAnimationFrame(()=>window.dispatchEvent(new Event('resize')));
 }
 function init() {
   if (root() && !observer) {
     observer=new MutationObserver(apply);
     observer.observe(root(),{childList:true});
   }
   apply();
   return {extras:Array.isArray(state.extras)?state.extras:[], settings:state.settings||{}};
 }
 function extras(ids) { state.extras=ids; persist(); apply(); }
 function settings(id,value) { state.settings=state.settings||{}; state.settings[id]=value; persist(); }
 function forget(id) { if(state.settings) delete state.settings[id]; if(state.spans) delete state.spans[id]; if(Array.isArray(state.order)) state.order=state.order.filter(k=>k!==id); persist(); }
 function reset() { state={extras:state.extras||[],settings:state.settings||{}}; persist(); apply(); }
 document.addEventListener('dragstart',e=>{
   const handle=e.target.closest?.('.studio-dock-handle');
   if(!handle) return;
   dragged=handle.closest('.studio-dock-panel');
   if(!dragged) return;
   e.dataTransfer.setData('text/plain',key(dragged));
   e.dataTransfer.effectAllowed='move';
 });
 document.addEventListener('dragover',e=>{
   const target=e.target.closest?.('.studio-dock-panel');
   if(!dragged||!target||target===dragged) return;
   e.preventDefault(); e.dataTransfer.dropEffect='move';
   nodes().forEach(n=>n.classList.toggle('studio-dock-over',n===target));
 });
 document.addEventListener('drop',e=>{
   const target=e.target.closest?.('.studio-dock-panel');
   if(!dragged||!target||target===dragged) return;
   e.preventDefault();
   const list=ordered().filter(n=>n!==dragged);
   const rect=target.getBoundingClientRect();
   const after=(e.clientY>rect.top+rect.height*.65) ||
      (e.clientY>rect.top+rect.height*.35 && e.clientX>rect.left+rect.width/2);
   list.splice(list.indexOf(target)+(after?1:0),0,dragged);
   state.order=list.map(key); persist(); apply();
   nodes().forEach(n=>n.classList.remove('studio-dock-over')); dragged=null;
 });
 document.addEventListener('dragend',()=>{dragged=null;nodes().forEach(n=>n.classList.remove('studio-dock-over'));});
 document.addEventListener('click',e=>{
   const button=e.target.closest?.('[data-dock-step]');
   if(!button) return;
   const panel=button.closest('.studio-dock-panel');
   if(!panel) return;
   const old=Number(panel.style.getPropertyValue('--dock-span')||panel.dataset.dockSpan||6);
   state.spans=state.spans||{};
   state.spans[key(panel)]=Math.max(3,Math.min(12,old+Number(button.dataset.dockStep)));
   persist(); apply();
 });
 window.leggedDock={init,apply,extras,settings,forget,reset};
})();
</script>
""")


@contextmanager
def dock_panel(key: str, title: str, span: int, *, remove=None):
    with ui.element("section").classes("studio-dock-panel").props(
        f'data-dock-key="{key}" data-dock-span="{span}"'
    ).style(f"--dock-span:{span}") as panel:
        with ui.row().classes("studio-dock-header items-center no-wrap gap-1"):
            with ui.row().classes("studio-dock-handle items-center no-wrap gap-2").props('draggable="true"'):
                ui.icon("drag_indicator", size="18px").classes("studio-muted")
                ui.label(title).classes("text-weight-medium text-caption")
            for icon, delta, tip in (("remove", -1, "Estrechar panel"), ("add", 1, "Ensanchar panel")):
                with ui.button(icon=icon).props(f'flat dense size=sm data-dock-step="{delta}"'):
                    ui.tooltip(tip)
            if remove is not None:
                with ui.button(icon="close", on_click=remove).props("flat dense size=sm"):
                    ui.tooltip("Cerrar panel")
        yield panel
