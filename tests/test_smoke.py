"""Smoke test headless: sobe o Streamlit e confere o health check."""
import os, subprocess, sys, time, urllib.request

def test_streamlit_headless():
    base = os.path.join(os.path.dirname(__file__), '..')
    p = subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', 'app.py', '--server.headless', 'true', '--server.port', '8599', '--browser.gatherUsageStats', 'false'],
                         cwd=base, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ok = False
        for _ in range(60):
            try: ok = urllib.request.urlopen('http://localhost:8599/_stcore/health', timeout=2).read() == b'ok'; break
            except Exception: time.sleep(1)
        assert ok
    finally: p.terminate()
