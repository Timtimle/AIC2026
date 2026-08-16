from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn


if __name__ == "__main__":
    host = os.getenv("AIC_UI_HOST", "127.0.0.1")
    port = int(os.getenv("AIC_UI_PORT", "8000"))
    uvicorn.run("src.api.server:app", host=host, port=port, reload=False)
