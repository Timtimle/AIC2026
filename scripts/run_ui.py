from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


def _probe_aic(host: str, port: int) -> dict:
    url = f"http://{host}:{port}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=0.8) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))
        if isinstance(data, dict) and any(k in data for k in ("kis_loaded", "kis_profile", "trake_loaded")):
            return data
    except Exception:
        pass
    return {}


def _listener_pids_windows(port: int) -> list[int]:
    try:
        text = subprocess.check_output(
            ["netstat", "-ano", "-p", "tcp"],
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return []
    pids: set[int] = set()
    needle = f":{port}"
    for raw in text.splitlines():
        line = raw.strip()
        if not line.upper().startswith("TCP") or "LISTENING" not in line.upper() or needle not in line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        local = parts[1]
        if not local.rsplit(":", 1)[-1] == str(port):
            continue
        try:
            pids.add(int(parts[-1]))
        except ValueError:
            pass
    return sorted(pids)


def _terminate_existing_aic(host: str, port: int) -> bool:
    health = _probe_aic(host, port)
    if not health:
        return False
    if os.name != "nt":
        return False
    pids = _listener_pids_windows(port)
    if not pids:
        raw = health.get("process_id")
        try:
            if raw:
                pids = [int(raw)]
        except Exception:
            pids = []
    if not pids:
        return False

    print(f"[UI] Existing AIC2026 server detected on {host}:{port}")
    print(f"[UI] Existing build : {health.get('kis_export_build', '<old/unknown>')}")
    print(f"[UI] Existing root  : {health.get('project_root', '<old server did not report root>')}")
    print(f"[UI] Replacing stale AIC2026 listener PID(s): {', '.join(map(str, pids))}")
    for pid in pids:
        if pid == os.getpid():
            continue
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass
    deadline = time.time() + 4.0
    while time.time() < deadline:
        if not _port_open(host, port):
            return True
        time.sleep(0.15)
    return not _port_open(host, port)


def main() -> None:
    host = os.getenv("AIC_UI_HOST", "127.0.0.1")
    port = int(os.getenv("AIC_UI_PORT", "8000"))

    # A repeated source of confusion was an older AIC server still owning port 8000
    # while a newly patched project was launched. Replace only listeners positively
    # identified through the AIC /api/health contract; never kill an unrelated app.
    if _port_open(host, port):
        if not _terminate_existing_aic(host, port):
            health = _probe_aic(host, port)
            print(f"ERROR: {host}:{port} is already in use.")
            if health:
                print("It looks like an AIC2026 UI, but it could not be safely replaced.")
                print(f"Live root : {health.get('project_root', '<unknown>')}")
                print(f"Live build: {health.get('kis_export_build', '<unknown>')}")
            else:
                print("The listener is not positively identified as AIC2026, so it was left untouched.")
            raise SystemExit(2)

    # Import the app object from THIS checkout directly. This avoids import-string
    # ambiguity when several AIC2026 copies exist on disk.
    from src.api.server import KIS_EXPORT_BUILD, KIS_PROFILE, SUBMISSION_EXPORT_BUILD, UI_DIR, app

    print("=" * 78)
    print("AIC2026 UI — verified local checkout")
    print(f"PROJECT ROOT : {ROOT}")
    print(f"UI DIRECTORY : {UI_DIR}")
    print(f"KIS BUILD    : {KIS_EXPORT_BUILD}")
    print(f"KIS TEMPORAL : {'OFF (FAST profile)' if KIS_PROFILE == 'fast' else 'AUTO high-confidence router ON'}")
    print(f"QA/TRK BUILD : {SUBMISSION_EXPORT_BUILD}")
    print(f"QA MODEL     : {os.getenv('AIC_QA_MODEL', 'gpt-5.6-sol')} ({os.getenv('AIC_QA_REASONING', 'medium')})")
    print(f"TRAKE DECOMP : {os.getenv('TRAKE_OPENAI_MODEL', 'gpt-5.6-sol')} ({os.getenv('TRAKE_OPENAI_REASONING', 'low')})")
    print(f"TRAKE VLM    : {os.getenv('TRAKE_VLM_MODEL', 'gpt-5.6-sol')} ({os.getenv('TRAKE_VLM_REASONING_COARSE', 'low')}/{os.getenv('TRAKE_VLM_REASONING_REFINE', 'medium')})")
    print(f"KIS PAGE     : http://{host}:{port}/kis")
    print("After startup, verify with: python scripts\\verify_live_kis_export.py")
    print("=" * 78)
    uvicorn.run(app, host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
