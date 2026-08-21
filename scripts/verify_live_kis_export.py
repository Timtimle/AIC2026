from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = os.getenv("AIC_UI_HOST", "127.0.0.1")
PORT = int(os.getenv("AIC_UI_PORT", "8000"))
BASE = f"http://{HOST}:{PORT}"
EXPECTED_BUILD = "official-submission-v8-20260820"


def get_text(path: str) -> tuple[str, dict[str, str]]:
    req = urllib.request.Request(BASE + path, headers={"Cache-Control": "no-cache"})
    with urllib.request.urlopen(req, timeout=3.0) as r:
        return r.read().decode("utf-8", "replace"), dict(r.headers.items())


def main() -> None:
    problems: list[str] = []
    try:
        health_text, _ = get_text("/api/health")
        health = json.loads(health_text)
    except Exception as exc:
        raise SystemExit(f"FAIL: cannot reach {BASE}/api/health: {exc}")

    live_root = str(health.get("project_root") or "")
    live_build = str(health.get("kis_export_build") or "")
    if not live_root:
        problems.append("live server is an OLD build and does not report project_root")
    elif Path(live_root).resolve() != ROOT.resolve():
        problems.append(f"WRONG PROJECT COPY: live={live_root!r}, expected={str(ROOT)!r}")
    if live_build != EXPECTED_BUILD:
        problems.append(f"WRONG BUILD: live={live_build!r}, expected={EXPECTED_BUILD!r}")

    try:
        html, headers = get_text("/kis")
    except Exception as exc:
        raise SystemExit(f"FAIL: cannot fetch live /kis: {exc}")
    if 'id="kis-export-top100"' not in html or "Export Top 100" not in html:
        problems.append("live /kis HTML does not contain the Export Top 100 button")
    if EXPECTED_BUILD not in html:
        problems.append("live /kis HTML does not reference the v6 build")
    served_header = headers.get("X-AIC-KIS-Build") or headers.get("x-aic-kis-build")
    if served_header != EXPECTED_BUILD:
        problems.append(f"/kis build header mismatch: {served_header!r}")

    js_path = f"/assets/kis.js?v={EXPECTED_BUILD}"
    try:
        js, _ = get_text(js_path)
    except Exception as exc:
        raise SystemExit(f"FAIL: cannot fetch live {js_path}: {exc}")
    if "exportTop100" not in js or "/api/kis/export-top100" not in js:
        problems.append("served kis.js does not contain the export handler/endpoint")
    if EXPECTED_BUILD not in js:
        problems.append("served kis.js is not the v6 build")

    print(f"Expected root : {ROOT}")
    print(f"Live root     : {live_root or '<unknown/old build>'}")
    print(f"Expected build: {EXPECTED_BUILD}")
    print(f"Live build    : {live_build or '<unknown/old build>'}")
    print(f"Live URL      : {BASE}/kis")
    if problems:
        print("\nFAIL:")
        for item in problems:
            print(f" - {item}")
        raise SystemExit(1)
    print("\nPASS: the browser URL is being served by THIS project and contains Export Top 100.")


if __name__ == "__main__":
    main()
