"""End-to-end scan orchestration and output writing."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .detector import DetectorConfig, detect
from .stac import BBox, Scene, load_pair, synthetic_pair
from .visualize import write_report


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def analyze_and_write(
    before: Scene,
    after: Scene,
    out: str | Path,
    *,
    config: DetectorConfig | None = None,
    timings: dict[str, float] | None = None,
    title: str = "Satellite imagery change report",
    report: bool = True,
) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result = detect(before, after, config)
    measured = dict(timings or {})
    measured.update(result.timings)
    start = time.perf_counter()
    write_json(out / "anomalies.geojson", result.geojson)
    if report:
        write_report(result.geojson, out / "report.html", before=before, after=after, title=title)
    measured["export_s"] = time.perf_counter() - start
    summary = dict(result.geojson["properties"])
    summary["timings"] = {k: round(v, 6) for k, v in measured.items()}
    summary["outputs"] = {
        "geojson": str(out / "anomalies.geojson"),
        **({"report": str(out / "report.html")} if report else {}),
    }
    write_json(out / "summary.json", summary)
    return summary


def scan(
    bbox: BBox,
    t0: str,
    t1: str,
    out: str | Path,
    *,
    max_cloud: float = 20.0,
    resolution: float = 20.0,
    config: DetectorConfig | None = None,
    report: bool = True,
) -> dict[str, Any]:
    start = time.perf_counter()
    pair = load_pair(bbox, t0, t1, max_cloud=max_cloud, resolution=resolution)
    summary = analyze_and_write(
        pair.before,
        pair.after,
        out,
        config=config,
        timings=pair.timings,
        title="Area of interest: " + ", ".join(f"{v:.4f}" for v in bbox),
        report=report,
    )
    summary["timings"]["total_s"] = round(time.perf_counter() - start, 6)
    write_json(Path(out) / "summary.json", summary)
    return summary


def demo(
    out: str | Path, *, size: int = 128, seed: int = 42, config: DetectorConfig | None = None
) -> dict[str, Any]:
    start = time.perf_counter()
    before, after = synthetic_pair(size=size, seed=seed)
    generation = time.perf_counter() - start
    return analyze_and_write(
        before,
        after,
        out,
        config=config,
        timings={"synthetic_generation_s": generation},
        title="Offline demonstration with known surface changes",
    )
