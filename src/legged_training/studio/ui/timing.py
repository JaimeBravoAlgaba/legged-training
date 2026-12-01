"""Robot timing workspace, backed by the offline reader and common dock."""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from nicegui import ui, run

from ...timing import FIELDS, STAGES, Profiles, analyze, export_csv, read_bag
from .dock import dock_panel
from .layout import notify_error
from .timing_diagram import NODES, EDGES, fmt, graph_values, update_key


@ui.page("/timing")
def timing_page():
    ui.navigate.to("/robots?tab=timing")


def profile_id(name, existing):
    key = re.sub(r"[^a-z0-9]+", "_", unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()).strip("_")[:80] or "profile"
    candidate, i = key, 2
    while candidate in existing:
        candidate = f"{key}_{i}"
        i += 1
    return candidate


async def confirm(message, action="Descartar"):
    with ui.dialog() as dialog, ui.card():
        ui.label(message)
        with ui.row():
            ui.button("Cancelar", on_click=lambda: dialog.submit(False)).props("flat")
            ui.button(action, on_click=lambda: dialog.submit(True), color="negative")
    return await dialog


async def ask_name(title, initial=""):
    with ui.dialog() as dialog, ui.card().classes("min-w-80"):
        ui.label(title).classes("studio-section")
        field = ui.input("Nombre", value=initial).props("outlined autofocus").classes("w-full")
        field.on("keydown.enter", lambda: dialog.submit(field.value))
        with ui.row():
            ui.button("Cancelar", on_click=lambda: dialog.submit(None)).props("flat")
            ui.button("Guardar", on_click=lambda: dialog.submit(field.value))
    return await dialog


def timing_panel(robot_name, toolbar):
    profiles = Profiles()
    s = dict(record=None, selected=None, data=None, active=None, dirty=False, busy=False,
             compare=None, compare_data=None, element=None, controls=False, signature=None,
             comparison_key=None)
    options = lambda: profiles.for_robot(robot_name)
    panel_names = {"pipeline":"Pipeline temporal", "timeline":"Cronograma temporal", "metrics":"Métricas"}

    def dock_call(key, show=True):
        ui.run_javascript(f"window.leggedDock.toggle({json.dumps(key)}, {str(show).lower()})")

    with toolbar:
        saved = ui.select(options(), label="Perfil", clearable=True).props("outlined dense").classes("studio-timing-profile").style("width:190px")
        import_button = ui.button("Importar rosbag", icon="folder_open").props("dense")
        save_button = ui.button("Guardar", icon="save").props("outline dense")
        with ui.button(icon="more_horiz").props('flat dense aria-label="Acciones de perfil"'):
            with ui.menu():
                rename_action = ui.menu_item("Renombrar perfil")
                adopt_action = ui.menu_item("Asociar perfil sin robot")
                export_action = ui.menu_item("Exportar CSV")
                delete_action = ui.menu_item("Eliminar perfil")
    with ui.column().classes("w-full gap-1 studio-timing-workspace"):
        with ui.row().classes("w-full items-center studio-timing-range-row"):
            start = ui.number("Desde (s)", value=0, min=0).props("outlined dense").classes("studio-timing-start").style("width:98px")
            with ui.column().classes("studio-timing-range gap-0"):
                with ui.row().classes("w-full items-center justify-between gap-1"):
                    ui.label("Intervalo temporal").classes("studio-muted text-caption")
                    duration_label = ui.label("0 s").classes("studio-muted text-caption")
                interval = ui.range(min=0, max=10000, step=1, value={"min":0,"max":10000}).props("dense").classes("w-full studio-timing-interval")
            end = ui.number("Hasta (s)", value=0, min=0).props("outlined dense").classes("studio-timing-end").style("width:98px")
            with ui.row().classes("studio-timing-settings items-center gap-2"):
                target = ui.number("Hz objetivo", min=0).props("outlined dense").style("width:112px")
                mode = ui.select(["Estadístico", "Por ciclo"], value="Estadístico", label="Vista").props("outlined dense").style("width:132px")
                with ui.button("Paneles", icon="dashboard_customize").props("flat dense"):
                    with ui.menu():
                        for key, title in panel_names.items():
                            ui.menu_item("Mostrar " + title, on_click=lambda key=key: dock_call(key))
                        ui.separator()
                        ui.menu_item("Restablecer distribución", on_click=lambda: ui.run_javascript("window.leggedDock.reset()"))
        with ui.row().classes("w-full items-center justify-between gap-1"):
            status = ui.label("Sin grabación").classes("studio-muted text-caption")
            summary = ui.label("Importa un rosbag o selecciona un perfil").classes("studio-muted text-caption")
        with ui.element("div").classes("studio-dock"):
            ui.element("div").classes("studio-dock-layer")
            with dock_panel("pipeline", panel_names["pipeline"], remove=lambda: dock_call("pipeline",False)):
                with ui.card().classes("studio-panel w-full").style("display:flex;flex-direction:column;overflow:hidden!important;gap:4px"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("Ejecución en nodos · edad de datos en conexiones").classes("studio-muted text-caption")
                        fit = ui.button(icon="fit_screen").props('flat dense aria-label="Encuadrar grafo"')
                    graph = ui.element("div").classes("w-full studio-timing-graph").style("flex:1 1 0;min-height:120px;overflow:hidden")
                    ui.label("RL esquemática · N/D: no disponible · edad ≠ latencia de transporte").classes("studio-muted text-caption")
            with dock_panel("timeline", panel_names["timeline"], remove=lambda: dock_call("timeline",False)):
                with ui.card().classes("studio-panel w-full").style("display:flex;flex-direction:column;gap:4px"):
                    with ui.row().classes("w-full items-center gap-1"):
                        previous = ui.button(icon="chevron_left").props('flat dense aria-label="Ciclo anterior"')
                        cycle = ui.number("Índice del ciclo", min=0, value=0, precision=0).props("outlined dense").style("width:115px")
                        following = ui.button(icon="chevron_right").props('flat dense aria-label="Ciclo siguiente"')
                        cycle_info = ui.label("Sin grabación").classes("studio-muted text-caption")
                    slider = ui.slider(min=0,max=1,value=0,step=1).props("dense").classes("w-full")
                    gantt_empty = ui.label("Importa un rosbag o selecciona un perfil").classes("studio-muted self-center").style("margin:auto")
                    gantt = ui.plotly(go.Figure(layout={"template":"plotly_dark"})).classes("w-full").style("flex:1;min-height:140px;width:100%")
                    gantt.set_visibility(False)
            with dock_panel("metrics", panel_names["metrics"], remove=lambda: dock_call("metrics",False)):
                with ui.card().classes("studio-panel w-full").style("display:flex;flex-direction:column;gap:6px"):
                    context = ui.label("Métricas globales").classes("studio-section")
                    with ui.row().classes("w-full items-center gap-1"):
                        metric = ui.select(FIELDS, value="period_ms", label="Variable", with_input=True).props("outlined dense").style("flex:1;min-width:145px")
                        global_button = ui.button(icon="public").props('flat dense aria-label="Todas las métricas"').tooltip("Todas las métricas")
                    compare = ui.select(options(), label="Comparar con", clearable=True).props("outlined dense").classes("w-full")
                    stats_box = ui.column().classes("w-full gap-1")
                    kind = ui.toggle(["Serie temporal","Histograma","Estadísticas"], value="Serie temporal").props("dense no-caps").classes("w-full")
                    chart_empty = ui.label("Importa un rosbag o selecciona un perfil").classes("studio-muted self-center").style("margin:auto")
                    chart = ui.plotly(go.Figure(layout={"template":"plotly_dark"})).classes("w-full").style("flex:1;min-height:180px;width:100%")
                    chart.set_visibility(False)
                    table_box = ui.column().classes("w-full")
        with ui.dialog() as import_dialog, ui.card().classes("studio-panel").style("width:min(620px,95vw)"):
            ui.label("Importar rosbag").classes("studio-section")
            ui.label("Directorio ROS 2, SQLite3, MCAP o ZIP").classes("studio-muted")
            path = ui.input("Ruta en el servidor").props("outlined dense").classes("w-full")
            load_button = ui.button("Abrir", icon="folder_open")
            upload = ui.upload(label="Subir .zip, .db3 o .mcap", auto_upload=True,
                               max_file_size=4*1024**3).props('accept=".zip,.db3,.mcap"').classes("w-full")
            progress = ui.linear_progress(value=0).props("indeterminate")
            progress.set_visibility(False)
            import_status = ui.label("").classes("studio-muted text-caption")
            ui.button("Cerrar", on_click=import_dialog.close).props("flat")

    def mark_dirty(value):
        s["dirty"] = bool(value)
        ui.run_javascript("window.studioDirty ??= new Set();"
                          "if (!window.studioDirtyHandler) {window.studioDirtyHandler=true;"
                          "window.addEventListener('beforeunload', e=>{if(window.studioDirty.size){e.preventDefault();e.returnValue='';}});}"
                          f"window.studioDirty.{'add' if value else 'delete'}('timing');")
        update_actions()

    def update_actions():
        busy, loaded, active = s["busy"], s["record"] is not None, s["active"] is not None
        for widget in (saved, import_button, load_button, upload):
            widget.set_enabled(not busy)
        for widget in (start,end,target,metric,mode,compare,global_button,kind):
            widget.set_enabled(loaded and not busy)
        interval.set_enabled(loaded and not busy and float(s["record"].time[-1])>0)
        save_button.set_enabled(loaded and s["dirty"] and not busy)
        rename_action.set_enabled(active and not busy)
        delete_action.set_enabled(active and not busy)
        adopt_action.set_enabled(not busy and bool(profiles.for_robot(None)))
        export_action.set_enabled(loaded and not busy)
        progress.set_visibility(busy)

    def set_busy(value):
        s["busy"] = value
        update_actions()

    def refresh_profiles():
        s["controls"] = True
        try:
            opts = options()
            saved.set_options(opts, value=s["active"] if s["active"] in opts else None)
            compare.set_options({k:v for k,v in opts.items() if k != s["active"]},
                                value=s["comparison_key"] if s["comparison_key"] in opts and s["comparison_key"] != s["active"] else None)
        finally:
            s["controls"] = False
        update_actions()

    def index():
        r = s["selected"]
        return min(max(0,int(cycle.value or 0)), len(r.receipt_ns)-1) if r is not None else 0

    def show_graph():
        payload = graph_values(s["data"],s["selected"],index(),mode.value=="Por ciclo",s["element"])
        ui.run_javascript(f"window.leggedTimingGraph.update({graph.id},{json.dumps(payload)})")

    def show_cycle():
        r = s["selected"]
        i = index()
        s["controls"] = True
        try:
            cycle.value = i
            slider.value = i
            cycle.props(f"max={len(r.receipt_ns)-1 if r is not None else 0}")
            slider.props(f"max={max(1,len(r.receipt_ns)-1) if r is not None else 1}")
        finally:
            s["controls"] = False
        for widget in (cycle, slider):
            widget.set_enabled(r is not None)
        previous.set_enabled(r is not None and i>0)
        following.set_enabled(r is not None and i<len(r.receipt_ns)-1)
        fig = go.Figure()
        fig.update_layout(template="plotly_dark", margin=dict(l=65,r=10,t=12,b=35),
                          barmode="overlay", xaxis_title="ms desde inicio de ciclo", showlegend=False)
        gantt.set_visibility(r is not None)
        gantt_empty.set_visibility(r is None)
        if r is not None:
            timestamp = (int(r.receipt_ns[i])-int(s["record"].receipt_ns[0]))*1e-9
            cycle_info.set_text(f"{i+1}/{len(r.receipt_ns)} · {timestamp:.3f} s · secuencia {int(r.column('sequence')[i])}")
            for stage in STAGES:
                begin=r.column(stage+"_start_ms")[i]
                duration=r.column("policy_compute_ms" if stage=="policy" else stage+"_ms")[i]
                if np.isfinite(begin) and np.isfinite(duration) and duration>=0:
                    fig.add_bar(y=[stage],x=[duration],base=[begin],orientation="h",name=stage,
                                hovertemplate="%{y}: %{x:.3f} ms<extra></extra>")
            period=r.column("period_ms")[i]
            if np.isfinite(period) and period>0:
                fig.add_vline(x=float(period),line_dash="dash",line_color="#d8a453")
            if not fig.data:
                fig.add_annotation(text="Sin inicios y duraciones disponibles",showarrow=False,xref="paper",yref="paper",x=.5,y=.5)
        else:
            cycle_info.set_text("Sin grabación")
        gantt.update_figure(fig)
        show_graph()

    def show_metrics():
        data=s["data"]
        stats_box.clear()
        table_box.clear()
        fig=go.Figure()
        fig.update_layout(template="plotly_dark",margin=dict(l=45,r=12,t=12,b=38),showlegend=s["compare"] is not None)
        available = data is not None and metric.value in FIELDS
        chart_empty.set_visibility(not available)
        chart.set_visibility(available and kind.value!="Estadísticas")
        if not available:
            chart.update_figure(fig)
            return
        key=metric.value
        unit=" ms" if key.endswith("_ms") else " s" if key.endswith("_s") else ""
        st=data["variables"][key]
        other=s["compare_data"]["variables"][key] if s["compare_data"] else None
        with stats_box:
            with ui.row().classes("w-full gap-3"):
                for label in ("p50","p95","p99","max"):
                    with ui.column().classes("gap-0"):
                        ui.label(label.upper()).classes("studio-muted text-caption")
                        ui.label(fmt(st[label],unit)).classes("text-weight-medium")
            flag=update_key(data,s["element"]) if s["element"] in NODES else None
            if flag:
                u=data["updates"][flag]
                ui.label(f"{fmt(u['frequency_hz'],' Hz')} · jitter {fmt(u['interval_ms']['std'],' ms')} · {u['count']}/{data['summary']['samples']} {'intentos' if flag.endswith('_ran') else 'actualizaciones'}").classes("studio-muted text-caption")
        if kind.value=="Estadísticas":
            with table_box:
                rows=[{"key":k,"actual":fmt(v),"other":fmt(other[k]) if other else "—"} for k,v in st.items()]
                columns=[{"name":"key","label":"Estadística","field":"key"},{"name":"actual","label":"Actual","field":"actual"}]
                if other:
                    columns.append({"name":"other","label":"Comparación","field":"other"})
                ui.table(columns=columns,rows=rows,row_key="key").props("dense flat").classes("w-full")
                with ui.expansion("Resumen de grabación").classes("w-full"):
                    for k,v in data["summary"].items():
                        ui.label(f"{k}: {fmt(v)}")
                    for bus, values in data["host_chain_proxy_ms"].items():
                        ui.label(f"Proxy host {bus.upper()} · P50 {fmt(values['p50'],' ms')} · P99 {fmt(values['p99'],' ms')}")
            return
        for label,r in (("Actual",s["selected"]),("Comparación",s["compare"])):
            if r is None:
                continue
            vals=r.column(key)
            if kind.value=="Histograma":
                counts,edges=np.histogram(vals[np.isfinite(vals)],bins=60)
                fig.add_bar(x=(edges[:-1]+edges[1:])/2,y=counts,name=label,opacity=.65)
            else:
                step=max(1,int(np.ceil(len(vals)/3000)))
                ids=[]
                for a in range(0,len(vals),step):
                    block=vals[a:a+step]
                    finite=np.flatnonzero(np.isfinite(block))
                    chosen={a+int(finite[np.argmin(block[finite])]),a+int(finite[np.argmax(block[finite])])} if len(finite) else {a}
                    missing=np.flatnonzero(~np.isfinite(block))
                    if len(missing):
                        chosen.add(a+int(missing[0]))
                    ids.extend(sorted(chosen))
                x=r.time[ids] + ((int(r.receipt_ns[0])-int(s["record"].receipt_ns[0]))*1e-9 if label=="Actual" else 0)
                y=vals[ids].copy()
                # Break lines at dropped/reset sequence boundaries even after decimation.
                seq=r.column("sequence")
                broken=np.r_[0,np.cumsum(np.diff(seq)!=1)]
                if len(ids)>1:
                    y[1:][np.diff(broken[ids])!=0]=np.nan
                fig.add_scatter(x=x,y=y,mode="lines",name=label,connectgaps=False)
        fig.update_layout(barmode="overlay",xaxis_title="s" if kind.value=="Serie temporal" else key)
        chart.update_figure(fig)

    def select_element(key=None):
        s["element"]=key
        if key in NODES:
            title,main,extra=NODES[key]
            keys=[main,*extra]
        elif key in EDGES:
            title,main=EDGES[key]
            keys=[main] if main else []
        else:
            title,keys="Métricas globales",FIELDS
        context.set_text(title)
        if not keys:
            keys=FIELDS
            context.set_text(title+" · sin medición directa")
        metric.set_options(keys,value=keys[0] if key else "period_ms")
        show_graph()
        show_metrics()

    def controls_signature():
        return (float(start.value or 0),float(end.value or 0),float(target.value) if target.value is not None else None)

    def sync_interval():
        duration = float(s["record"].time[-1])
        a,b,_ = controls_signature()
        interval.value = {"min":round(10000*a/duration) if duration else 0,
                          "max":round(10000*b/duration) if duration else 10000}

    async def range_changed(event):
        if s["controls"] or s["busy"] or s["record"] is None:
            return
        values = event.args
        if not isinstance(values, dict) or not {"min","max"} <= values.keys():
            return
        times = s["record"].time
        duration = float(times[-1])
        # Normalize the visual axis to avoid floating-point slider steps;
        # snap each handle to the nearest actual recorded timestamp.
        def nearest(value):
            wanted = min(10000,max(0,float(value)))*duration/10000
            i = min(len(times)-1,int(np.searchsorted(times,wanted)))
            if i and wanted-times[i-1] <= times[i]-wanted:
                i -= 1
            return float(times[i])
        s["controls"] = True
        try:
            start.value,end.value = nearest(values["min"]),nearest(values["max"])
        finally:
            s["controls"] = False
        await apply()

    async def apply():
        if s["record"] is None or s["controls"] or s["busy"]:
            return
        try:
            signature=controls_signature()
            if signature==s["signature"]:
                sync_interval()
                return
            duration = float(s["record"].time[-1])
            if not 0 <= signature[0] <= signature[1] <= duration+1e-12:
                raise ValueError("Selecciona un intervalo dentro de la grabación")
            set_busy(True)
            old_stamp = int(s["selected"].receipt_ns[index()])
            selected=await run.io_bound(s["record"].select,signature[0],signature[1])
            data=await run.io_bound(analyze,selected,signature[2])
            s.update(selected=selected,data=data,signature=signature)
            s["controls"]=True
            try:
                cycle.value=min(len(selected.receipt_ns)-1,int(np.searchsorted(selected.receipt_ns,old_stamp)))
                sync_interval()
            finally:
                s["controls"]=False
            mark_dirty(True)
            render()
        except Exception as exc:
            notify_error(exc)
            if s["signature"] is not None:
                s["controls"]=True
                try:
                    start.value,end.value,target.value=s["signature"]
                    sync_interval()
                finally:
                    s["controls"]=False
        finally:
            set_busy(False)

    def render():
        d=s["data"]["summary"]
        summary.set_text(f"{d['samples']} ciclos · {fmt(d['frequency_hz'],' Hz')} · jitter {fmt(d['jitter_std_ms'],' ms')} · P99 {fmt(d['period_p99_ms'],' ms')} · pérdidas {d['missing_sequences']}")
        status.set_text(f"{'Sin guardar · ' if s['dirty'] else ''}{s['record'].width} campos · {d['samples']} muestras")
        show_cycle()
        show_metrics()

    async def set_record(record, active=None, hz=None):
        selected=record
        data=await run.io_bound(analyze,selected,hz)
        s.update(record=record,selected=selected,data=data,active=active,compare=None,compare_data=None,comparison_key=None,element=None)
        s["controls"]=True
        try:
            start.value=0
            end.value=float(record.time[-1])
            start.props(f"max={end.value}")
            end.props(f"max={end.value}")
            duration_label.set_text(f"0 – {float(record.time[-1]):.3f} s")
            sync_interval()
            target.value=hz
            cycle.value=0
        finally:
            s["controls"]=False
        s["signature"]=controls_signature()
        refresh_profiles()
        mark_dirty(active is None)
        select_element()
        render()

    async def can_replace():
        return not s["dirty"] or await confirm("Hay mediciones sin guardar. ¿Descartarlas?")

    async def load(source, source_label=None):
        if s["busy"]:
            return
        set_busy(True)
        import_status.set_text("Leyendo /debug/timing…")
        try:
            loop=asyncio.get_running_loop()
            def report(count):
                loop.call_soon_threadsafe(lambda: import_status.set_text(f"{count:,} muestras leídas"))
            record=await run.io_bound(read_bag,source,report)
            if source_label:
                record.source=source_label
            await set_record(record)
            import_dialog.close()
        except Exception as exc:
            import_status.set_text(str(exc))
            notify_error(exc)
        finally:
            set_busy(False)

    async def open_import():
        if await can_replace():
            import_status.set_text("")
            import_dialog.open()

    async def uploaded(event):
        try:
            with tempfile.TemporaryDirectory(prefix="legged-upload-") as directory:
                modern=getattr(event,"file",None)
                filename=Path(modern.name if modern is not None else event.name).name
                if Path(filename).suffix.lower() not in (".zip",".db3",".mcap"):
                    raise ValueError("Formato de rosbag no admitido")
                destination=Path(directory)/filename
                if modern is not None:
                    await modern.save(destination)
                else:
                    def copy():
                        with destination.open("wb") as stream:
                            shutil.copyfileobj(event.content,stream)
                    await run.io_bound(copy)
                await load(destination,"upload:"+filename)
        except Exception as exc:
            notify_error(exc)
        finally:
            upload.reset()

    async def open_profile(event):
        key=event.value
        if s["controls"] or key==s["active"] or s["busy"]:
            return
        if not key:
            refresh_profiles()
            return
        if not await can_replace():
            refresh_profiles()
            return
        set_busy(True)
        try:
            if key not in options():
                raise ValueError("El perfil no pertenece al robot")
            meta,record=await run.io_bound(profiles.load,key)
            await set_record(record,key,meta["summary"]["target_hz"])
        except Exception as exc:
            notify_error(exc)
            refresh_profiles()
        finally:
            set_busy(False)

    async def save():
        if s["record"] is None or s["busy"]:
            return
        if controls_signature()!=s["signature"]:
            await apply()
            if controls_signature()!=s["signature"]:
                return
        initial=options().get(s["active"],"")
        name=await ask_name("Guardar copia del perfil" if s["active"] else "Guardar perfil",initial+" copia" if initial else "")
        if not name or not name.strip():
            return
        key=profile_id(name,profiles.list())
        set_busy(True)
        try:
            a,b,hz=s["signature"]
            await run.io_bound(lambda: profiles.save(key,s["record"],start=a,end=b,robot=robot_name,target_hz=hz,name=name.strip()))
            # Keep full recording in memory; saved interval is a snapshot.
            s["active"]=key
            refresh_profiles()
            mark_dirty(False)
            render()
            ui.notify("Perfil guardado",type="positive")
        except Exception as exc:
            notify_error(exc)
        finally:
            set_busy(False)

    async def rename():
        key=s["active"]
        if not key or key not in options():
            return
        name=await ask_name("Renombrar perfil",options()[key])
        if name:
            try:
                profiles.rename(key,name,robot_name)
                refresh_profiles()
            except Exception as exc:
                notify_error(exc)

    async def adopt():
        entries=profiles.for_robot(None)
        if not entries:
            ui.notify("No hay perfiles sin robot",type="info")
            return
        with ui.dialog() as dialog, ui.card():
            choice=ui.select(entries,label="Perfil sin robot").style("min-width:240px")
            ui.button("Asociar a "+robot_name,on_click=lambda: dialog.submit(choice.value))
            ui.button("Cancelar",on_click=lambda: dialog.submit(None)).props("flat")
        key=await dialog
        if key:
            try:
                profiles.assign(key,robot_name)
                refresh_profiles()
            except Exception as exc:
                notify_error(exc)

    async def delete():
        key=s["active"]
        if key and await confirm(f"¿Eliminar {options().get(key,key)}?","Eliminar"):
            try:
                profiles.delete(key)
                s["active"]=None
                refresh_profiles()
                mark_dirty(s["record"] is not None)
                if s["data"]:
                    render()
            except Exception as exc:
                notify_error(exc)

    async def comparison(event):
        if s["controls"] or s["busy"] or event.value==s["comparison_key"]:
            return
        set_busy(True)
        try:
            key=event.value
            if key and key not in options():
                raise ValueError("El perfil no pertenece al robot")
            s["comparison_key"]=key
            s["compare"]=(await run.io_bound(profiles.load,key))[1] if key else None
            s["compare_data"]=await run.io_bound(analyze,s["compare"]) if key else None
            show_metrics()
        except Exception as exc:
            s.update(comparison_key=None,compare=None,compare_data=None)
            refresh_profiles()
            notify_error(exc)
        finally:
            set_busy(False)

    async def export():
        if s["selected"] is None:
            return
        try:
            with tempfile.TemporaryDirectory() as directory:
                destination=Path(directory)/"timing.csv"
                await run.io_bound(export_csv,s["selected"],destination)
                ui.download(destination.read_bytes(),"timing.csv")
        except Exception as exc:
            notify_error(exc)

    def change_cycle(value):
        if s["controls"] or s["selected"] is None:
            return
        s["controls"]=True
        try:
            cycle.value=min(max(0,int(value or 0)),len(s["selected"].receipt_ns)-1)
            slider.value=cycle.value
        finally:
            s["controls"]=False
        show_cycle()

    async def open_path():
        await load(path.value)

    async def initialize():
        await ui.run_javascript("window.leggedDock.init()")
        show_cycle()
        update_actions()

    import_button.on_click(open_import)
    save_button.on_click(save)
    load_button.on_click(open_path)
    upload.on_upload(uploaded)
    saved.on_value_change(open_profile)
    compare.on_value_change(comparison)
    rename_action.on("click",rename)
    adopt_action.on("click",adopt)
    delete_action.on("click",delete)
    export_action.on("click",export)
    for widget in (start,end,target):
        widget.on("blur",apply)
        widget.on("keydown.enter",apply)
    interval.on("change",range_changed,js_handler="(value)=>emit(value)")
    mode.on_value_change(lambda: show_graph())
    cycle.on_value_change(lambda e: change_cycle(e.value))
    slider.on_value_change(lambda e: change_cycle(e.value))
    previous.on_click(lambda: change_cycle(index()-1))
    following.on_click(lambda: change_cycle(index()+1))
    metric.on_value_change(lambda: show_metrics())
    kind.on_value_change(lambda: show_metrics())
    global_button.on_click(lambda: select_element())
    graph.on("timing-select",lambda e: select_element(e.args),js_handler="(e)=>emit(e.detail)")
    fit.on_click(lambda: ui.run_javascript(f"window.leggedTimingGraph.fit({graph.id})"))
    update_actions()
    ui.timer(.15,initialize,once=True)
    return lambda: (s["dirty"], s["busy"])
