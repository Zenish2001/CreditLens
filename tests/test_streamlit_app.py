"""Run the Streamlit smoke test (scripts/test_app.py) under pytest."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_page_and_interaction():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "test_app.py")],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
