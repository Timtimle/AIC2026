from __future__ import annotations

"""Research-only quality comparison for AIC2026 evaluation snapshots.

Unlike ``evaluate_aic2026.py compare``, this utility intentionally does *not*
act as a regression gate.  It is meant for ablations where the official gate
correctly reports INCOMPARABLE (for example after rebuilding the OCR index or
switching KIS research profiles).  It prints quality metrics side-by-side and
never declares a candidate accepted.
"""

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, dict) or not isinstance(value.get("results"), dict):
        raise ValueError(f"not an AIC2026 evaluation snapshot: {path}")
    return value


def _quality_metrics(snapshot: dict[str, Any]) -> dict[str, tuple[float | None, int | None, int | None]]:
    root = snapshot.get("results", {}).get("metrics", {})
    out: dict[str, tuple[float | None, int | None, int | None]] = {}

    def walk(value: Any, prefix: str = "") -> None:
        if not isinstance(value, dict):
            return
        if value.get("kind") == "quality" and "value" in value:
            metric_value = value.get("value")
            out[prefix] = (
                float(metric_value) if isinstance(metric_value, (int, float)) else None,
                int(value["hit_count"]) if isinstance(value.get("hit_count"), int) else None,
                int(value["denominator"]) if isinstance(value.get("denominator"), int) else None,
            )
            return
        for key, child in value.items():
            if isinstance(child, dict):
                walk(child, f"{prefix}.{key}" if prefix else str(key))

    walk(root)
    return out


def _fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Research-only AIC2026 snapshot quality diff")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--only", nargs="*", default=[], help="optional metric-prefix filters")
    args = parser.parse_args()

    base = _load(args.baseline)
    cand = _load(args.candidate)
    bm = _quality_metrics(base)
    cm = _quality_metrics(cand)
    keys = sorted(set(bm) | set(cm))
    filters = tuple(str(x) for x in args.only)
    if filters:
        keys = [k for k in keys if k.startswith(filters)]

    print("RESEARCH-ONLY COMPARISON — NOT A REGRESSION GATE")
    print(f"baseline : {args.baseline}")
    print(f"candidate: {args.candidate}")
    print()
    print(f"{'metric':52} {'baseline':>10} {'candidate':>10} {'delta':>10} {'hits':>13}")
    print("-" * 101)
    improved = regressed = unchanged = unavailable = 0
    for key in keys:
        bv, bh, bd = bm.get(key, (None, None, None))
        cv, ch, cd = cm.get(key, (None, None, None))
        if bv is None or cv is None:
            delta_text = "N/A"
            unavailable += 1
        else:
            delta = cv - bv
            delta_text = f"{delta:+.4f}"
            if delta > 1e-12:
                improved += 1
            elif delta < -1e-12:
                regressed += 1
            else:
                unchanged += 1
        hits = ""
        if ch is not None and cd is not None:
            hits = f"{ch}/{cd}"
        elif bh is not None and bd is not None:
            hits = f"base {bh}/{bd}"
        print(f"{key:52} {_fmt(bv):>10} {_fmt(cv):>10} {delta_text:>10} {hits:>13}")

    print()
    print(f"improved={improved} unchanged={unchanged} regressed={regressed} unavailable={unavailable}")
    print("Use the official evaluator/gate for acceptance whenever snapshots are compatible.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
