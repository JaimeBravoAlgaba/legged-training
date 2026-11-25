"""Exercise the visual experiment editor without running Isaac."""
from playwright.sync_api import sync_playwright, expect

with sync_playwright() as p:
    browser=p.chromium.launch()
    page=browser.new_page(viewport={"width":1920,"height":1080})
    page.goto("http://127.0.0.1:8765/experiments")
    expect(page.locator(".studio-dock-panel")).to_have_count(5)
    expect(page.locator(".studio-dock-split")).to_have_count(4,timeout=20000)
    page.get_by_role("button",name="soberano_static_residual_v2_mixed",exact=True).click()
    expect(page.locator('[data-dock-key="summary"]')).to_contain_text("6,144,000")
    panel=page.locator('[data-dock-key="parameters"]')
    envs=panel.get_by_label("Entornos",exact=True)
    envs.fill("64")
    envs.press("Tab")
    expect(page.locator('[data-dock-key="summary"]')).to_contain_text("3,072,000")
    expect(page.locator('[data-dock-key="yaml"]')).to_contain_text("num_envs: 64")
    page.get_by_role("button",name="Validar",exact=True).click()
    expect(page.get_by_text("Configuración validada",exact=True)).to_be_visible(timeout=15000)
    panel.get_by_role("tab",name="PPO",exact=True).click()
    expect(panel.get_by_label("Learning epochs",exact=True)).to_be_visible()
    panel.get_by_role("tab",name="Comandos",exact=True).click()
    expect(panel.get_by_label("Combinados",exact=True)).to_be_visible()
    browser.close()
