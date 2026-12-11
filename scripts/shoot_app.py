"""Screenshot every page of the running app so the layout can be eyeballed.

The palette validator checks colour, not geometry. This catches label
collisions, overflow and spacing problems that no headless assertion will.

Usage:  .venv/bin/python scripts/shoot_app.py [base_url] [outdir]
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/cr_shots")
OUT.mkdir(parents=True, exist_ok=True)

FULL = "--viewport" not in sys.argv

PAGES = ["Overview", "Data Explorer", "Feature Selection", "Model Performance", "Risk Calculator"]


def settle(page, ms=2500):
    page.wait_for_timeout(ms)


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=2)
    page.goto(BASE, wait_until="networkidle")
    settle(page, 5000)

    for name in PAGES:
        try:
            page.get_by_text(name, exact=True).first.click()
        except Exception as exc:  # noqa: BLE001
            print(f"  could not click {name}: {exc}")
        settle(page)
        path = OUT / f"{name.lower().replace(' ', '_')}.png"
        page.screenshot(path=str(path), full_page=FULL)
        print(f"shot {path}")

    browser.close()
print("done")
