"""Exercise independent recipes and implicit validation without Isaac."""
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

with sync_playwright() as p:
    browser=p.chromium.launch()
    page=browser.new_page(viewport={"width":1920,"height":1080})
    errors=[]
    page.on("pageerror",lambda err:errors.append(str(err)))
    page.goto("http://127.0.0.1:8765/experiments")
    panels=page.locator(".recipe-panel")
    expect(panels).to_have_count(1,timeout=15000)
    first=panels.nth(0)
    expect(first.locator(".recipe-name input")).to_have_value("soberano_static_residual")
    expect(first.locator(".recipe-ingredient")).to_have_count(4)
    expect(first.get_by_text("COMPONENTES",exact=True)).to_be_visible()
    expect(first.get_by_text("INGREDIENTES",exact=True)).to_have_count(0)
    page.wait_for_function("""() => {
        const dock=document.querySelector('.studio-dock');
        const panel=document.querySelector('.recipe-panel');
        return dock.clientWidth>=1000 && Math.abs(panel.offsetWidth-(dock.clientWidth-7)/2)<3;
    }""")
    # The same recipe fills the workspace on a narrower window.
    page.set_viewport_size({"width":1000,"height":800})
    page.wait_for_function("""() => {
        const dock=document.querySelector('.studio-dock');
        return dock.clientWidth<1000 && Math.abs(document.querySelector('.recipe-panel').offsetWidth-dock.clientWidth)<3;
    }""")
    page.set_viewport_size({"width":1920,"height":1080})
    expect(page.get_by_role("button",name="Validar",exact=True)).to_have_count(0)
    expect(first.get_by_label("Física (Hz)",exact=True)).not_to_be_visible()
    first.get_by_text("Opciones avanzadas",exact=True).click()
    expect(first.get_by_label("Física (Hz)",exact=True)).to_be_visible()
    body=first.locator(".recipe-body")
    page.wait_for_function("""() => {
        const body=document.querySelector('.recipe-body');
        return body.scrollHeight>body.clientHeight+20 && getComputedStyle(body).overflowY==='auto';
    }""")
    page.wait_for_function("""() => {
        const e=document.querySelector(".recipe-body");
        e.scrollTop=e.scrollHeight;
        return e.scrollTop>0 && e.querySelector(".recipe-advanced").getBoundingClientRect().bottom<=e.getBoundingClientRect().bottom+2;
    }""")
    expect(first.get_by_role("button",name="Entrenar",exact=True)).to_be_in_viewport()
    expect(first.locator(".recipe-name input")).to_be_in_viewport()
    first.get_by_text("Opciones avanzadas",exact=True).click()
    expect(first.get_by_label("Física (Hz)",exact=True)).not_to_be_visible()
    first.locator(".recipe-menu").click()
    page.get_by_text("Duplicar",exact=True).click()
    expect(panels).to_have_count(2)
    expect(page.locator(".studio-dock-split")).to_have_count(1,timeout=15000)
    second=panels.nth(1)
    page.wait_for_function("""() => {
        const [a,b]=document.querySelectorAll('.recipe-panel');
        const dock=document.querySelector('.studio-dock');
        return Math.abs(a.offsetWidth-b.offsetWidth)<3 && Math.abs(a.offsetWidth+b.offsetWidth+7-dock.clientWidth)<3;
    }""")
    expect(second.get_by_text("Sin guardar",exact=True)).to_be_visible()
    test_name="studio_recipe_browser_test"
    file=Path("configs/experiments")/(test_name+".yaml")
    assert not file.exists()
    try:
        second.locator(".recipe-name input").fill(test_name)
        field=second.get_by_label("Entornos",exact=True)
        field.click()
        field.press("Control+a")
        field.press_sequentially("64",delay=100)
        field.press("Tab")
        expect(first.get_by_label("Entornos",exact=True)).to_have_value("128")
        expect(second.get_by_label("Entornos",exact=True)).to_have_value("64")
        page.get_by_text("Comparar",exact=True).click()
        expect(second.locator(".recipe-different")).to_have_count(1)
        second.get_by_role("button",name="Guardar",exact=True).click()
        expect(second.get_by_text("Guardado",exact=True)).to_be_visible(timeout=15000)
        assert file.exists()
        assert "num_envs: 64" in file.read_text()
        page.wait_for_function("""name => {
            const items=JSON.parse(localStorage.getItem("legged-studio-open-recipes-v1")||"[]");
            return items.length===2 && items.some(item=>item.name===name);
        }""",arg=test_name)
        page.reload()
        expect(panels).to_have_count(2,timeout=15000)
        expect(panels.nth(1).locator(".recipe-name input")).to_have_value(test_name)
        expect(panels.nth(1).get_by_label("Entornos",exact=True)).to_have_value("64")
        second=panels.nth(1)
        scale=second.get_by_label("Δq (rad)",exact=True)
        scale.fill("0.2")
        scale.press("Tab")
        second.get_by_role("button",name="Entrenar",exact=True).click()
        expect(second.locator(".recipe-error")).to_contain_text("action scale",timeout=15000)
        expect(page.get_by_text("Nuevo entrenamiento PPO",exact=True)).to_have_count(0)
        scale.fill("0.05")
        scale.press("Tab")
        second.get_by_role("button",name="Entrenar",exact=True).click()
        expect(page.get_by_text("Nuevo entrenamiento PPO",exact=True)).to_be_visible()
        expect(page.get_by_text("Desde cero",exact=True)).to_be_visible()
        expect(page.get_by_text("Desde checkpoint (fine-tuning)",exact=True)).to_be_visible()
        expect(page.get_by_label("Nombre de la ejecución",exact=True)).to_be_visible()
        assert not errors,errors
    finally:
        file.unlink(missing_ok=True)
        browser.close()
