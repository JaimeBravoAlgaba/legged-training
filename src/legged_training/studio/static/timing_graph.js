/* Local, dependency-free directed timing graph. Keep viewport and nodes between samples. */
(() => {
  const ns = 'http://www.w3.org/2000/svg';
  const base = [10,5,1120,325];
  const positions = {
    read:[20,155,150,100,'Lectura HAL','hardware'],
    estimator:[245,155,150,100,'Estimador','processing'],
    locomotion:[470,155,150,100,'Locomoción','processing'],
    controller:[695,155,180,100,'Controlador articular','processing'],
    write:[970,155,150,100,'Escritura HAL','hardware'],
    policy:[480,15,170,100,'Política residual RL','policy']
  };
  const links = {
    measurements:['read','estimator','M170 205 H245',208,173,'Medidas'],
    state:['estimator','locomotion','M395 205 H470',432,173,'Estado estimado'],
    nominal:['locomotion','controller','M620 205 H695',658,173,'Ref. nominal'],
    command:['controller','write','M875 205 H970',922,173,'Comando'],
    joints:['read','controller','M95 255 V320 H765 V255',430,298,'Estado articular'],
    observations:['estimator','policy','M320 155 V65 H480',395,35,'Observaciones RL',true],
    residual:['policy','controller','M650 65 H785 V155',742,35,'Referencia residual',true]
  };
  const make=(tag,attrs={},parent)=>{const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(parent)parent.append(e);return e;};
  function mount(el) {
    if(el._timingGraph)return el._timingGraph;
    const svg=make('svg',{viewBox:base.join(' '),role:'group','aria-label':'Pipeline temporal',width:'100%',height:'100%'},el);
    svg.style.cssText='display:block;touch-action:none;user-select:none;background:#111720;border-radius:6px;min-height:120px';
    const defs=make('defs',{},svg), id='timing-arrow-'+el.id;
    const marker=make('marker',{id,viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:7,markerHeight:7,orient:'auto-start-reverse'},defs);
    make('path',{d:'M0 0 L10 5 L0 10 z',fill:'#91a3c2'},marker);
    const groups={}, texts={};
    const text=(parent,x,y,label,size=12)=>{const t=make('text',{x,y,'text-anchor':'middle',fill:'#dce4f1','font-size':size,'font-family':'system-ui,sans-serif'},parent);t.textContent=label;return t};
    function interactive(key,title,group){
      group.dataset.graphKey=key;group.setAttribute('role','button');group.setAttribute('tabindex','0');group.setAttribute('aria-label',title);group.style.cursor='pointer';
      const choose=()=>el.dispatchEvent(new CustomEvent('timing-select',{detail:key}));
      group.addEventListener('click',choose);group.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose()}});
      groups[key]=group;
    }
    for(const [key,[from,to,path,x,y,title,dashed]] of Object.entries(links)){
      const g=make('g',{},svg);interactive(key,title,g);
      make('path',{d:path,fill:'none',stroke:'transparent','stroke-width':20},g);
      const line=make('path',{d:path,fill:'none',stroke:'#91a3c2','stroke-width':2,'marker-end':'url(#'+id+')','pointer-events':'none'},g);
      if(dashed)line.setAttribute('stroke-dasharray','6 5');
      const label=text(g,x,y,title,11);label.style.paintOrder='stroke';label.style.stroke='#111720';label.style.strokeWidth=4;
      texts[key]=[text(g,x,y+14,'N/D',10)];texts[key][0].style.paintOrder='stroke';texts[key][0].style.stroke='#111720';texts[key][0].style.strokeWidth=4;
      g._line=line;g._related=[from,to];
    }
    for(const [key,[x,y,w,h,title,type]] of Object.entries(positions)){
      const g=make('g',{},svg);interactive(key,title,g);
      const fill=type==='hardware'?'#252e3b':type==='policy'?'#352b4c':'#233452';
      g._rect=make('rect',{x,y,width:w,height:h,rx:9,fill,stroke:'#566985','stroke-width':1.5},g);
      const titleEl=text(g,x+w/2,y+22,title,14);titleEl.setAttribute('font-weight','600');
      texts[key]=[text(g,x+w/2,y+44,'N/D',13),text(g,x+w/2,y+62,'',12),text(g,x+w/2,y+80,'',12)];
    }
    let view=[...base], drag=null;
    const paint=()=>svg.setAttribute('viewBox',view.join(' '));
    const point=e=>{const p=svg.createSVGPoint();p.x=e.clientX;p.y=e.clientY;return p.matrixTransform(svg.getScreenCTM().inverse())};
    svg.addEventListener('wheel',e=>{e.preventDefault();const p=point(e),scale=Math.exp(Math.max(-.4,Math.min(.4,e.deltaY*.0015)));const w=Math.max(280,Math.min(2600,view[2]*scale)),k=w/view[2];view=[p.x+(view[0]-p.x)*k,p.y+(view[1]-p.y)*k,w,view[3]*k];paint()},{passive:false});
    svg.addEventListener('pointerdown',e=>{if(e.button!==0||e.target.closest('[data-graph-key]'))return;drag={p:point(e)};svg.setPointerCapture(e.pointerId);svg.style.cursor='grabbing'});
    svg.addEventListener('pointermove',e=>{if(!drag)return;const p=point(e);view[0]-=p.x-drag.p.x;view[1]-=p.y-drag.p.y;paint()});
    const stop=()=>{drag=null;svg.style.cursor='default'};svg.addEventListener('pointerup',stop);svg.addEventListener('pointercancel',stop);
    const api={fit(){view=[...base];paint()},update(payload){
      for(const [key,vals] of Object.entries(payload.values))texts[key]?.forEach((t,i)=>t.textContent=vals[i]||'');
      for(const [key,g] of Object.entries(groups)){
        const active=key===payload.selected, related=g._related?.includes(payload.selected)||groups[payload.selected]?._related?.includes(key);
        if(g._rect){g._rect.setAttribute('stroke',active?'#aabaff':related?'#8193ff':'#566985');g._rect.setAttribute('stroke-width',active?3:1.5)}
        if(g._line){g._line.setAttribute('stroke',active||related?'#aabaff':'#91a3c2');g._line.setAttribute('stroke-width',active?4:related?3:2)}
        g.setAttribute('aria-pressed',String(active));
      }
    }};
    el._timingGraph=api;return api;
  }
  window.leggedTimingGraph={update(id,data){const el=document.getElementById('c'+id);if(el)mount(el).update(data)},fit(id){document.getElementById('c'+id)?._timingGraph?.fit()}};
})();
