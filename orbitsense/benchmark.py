"""Reproducible live and offline performance measurements."""

from __future__ import annotations

import os
import platform
import statistics
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

from .detector import DetectorConfig, detect
from .pipeline import write_json
from .stac import BBox, load_pair, synthetic_pair
from .visualize import write_report

DEFAULT_BBOX: BBox = (35.25, 27.89, 35.33, 27.96)
DEFAULT_T0 = "2020-08-01/2020-08-31"
DEFAULT_T1 = "2025-08-01/2025-08-31"


def run_benchmark(
    out: str | Path,
    *,
    offline: bool = False,
    bbox: BBox = DEFAULT_BBOX,
    t0: str = DEFAULT_T0,
    t1: str = DEFAULT_T1,
    resolution: float = 20.0,
    max_cloud: float = 20.0,
    repeats: int = 3,
    size: int = 256,
    config: DetectorConfig | None = None,
) -> dict[str, Any]:
    if repeats < 1:
        raise ValueError("Repeats must be at least 1")
    cfg = config or DetectorConfig()
    out = Path(out)
    start = time.perf_counter()
    if offline:
        before, after = synthetic_pair(size=size, resolution=resolution)
        ingestion = {"synthetic_generation_s": time.perf_counter() - start}
    else:
        pair = load_pair(bbox, t0, t1, resolution=resolution, max_cloud=max_cloud)
        before, after = pair.before, pair.after
        ingestion = dict(pair.timings)

    runs = []
    for _ in range(repeats):
        result = detect(before, after, cfg)
        runs.append(dict(result.timings))

    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "anomalies.geojson", result.geojson)
    write_report(
        result.geojson,
        out / "report.html",
        before=before,
        after=after,
        title="Offline benchmark" if offline else "Benchmark: " + ", ".join(map(str, bbox)),
    )
    export_s = time.perf_counter() - start

    median = {key: statistics.median(run[key] for run in runs) for key in runs[0]}
    analysis = median["spectral_s"] + median["inference_s"]
    valid = int(result.geojson["properties"]["valid_pixels"])
    total = int(result.geojson["properties"]["total_pixels"])
    end_to_end = sum(ingestion.values()) + sum(median.values()) + export_s
    record = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "synthetic" if offline else "live",
        "bbox": list(before.bbox),
        "t0": None if offline else t0,
        "t1": None if offline else t1,
        "resolution_m": resolution,
        "max_cloud": None if offline else max_cloud,
        "before": before.metadata,
        "after": after.metadata,
        "grid_shape": list(before.grid.shape),
        "total_pixels": total,
        "valid_pixels": valid,
        "repeats": repeats,
        "timings": {
            **{k: round(v, 6) for k, v in ingestion.items()},
            **{k: round(v, 6) for k, v in median.items()},
            "spectral_and_inference_s": round(analysis, 6),
            "export_s": round(export_s, 6),
            "pipeline_s": round(end_to_end, 6),
        },
        "detection_runs": runs,
        "throughput": {
            "valid_pixels_per_s": round(valid / analysis, 2),
            "grid_pixels_per_s": round(total / analysis, 2),
            "detection_pixels_per_s": round(total / sum(median.values()), 2),
        },
        "anomalies_detected": result.geojson["properties"]["anomaly_count"],
        "changed_area_ha": result.geojson["properties"]["changed_area_ha"],
        "by_class": result.geojson["properties"]["by_class"],
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "processor": cpu_name(),
            "packages": {
                name: version(name)
                for name in ("numpy", "scipy", "scikit-learn", "rasterio", "shapely")
            },
        },
    }
    write_json(out / "benchmark.json", record)
    return record


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def format_benchmark(record: dict[str, Any]) -> str:
    t = record["timings"]
    rows = []
    labels = [
        ("stac_search_s", "STAC search (both periods)"),
        ("cog_read_s", "Windowed COG reads and alignment"),
        ("synthetic_generation_s", "Synthetic scene generation"),
        ("spectral_s", "Cloud masking and spectral indices"),
        ("inference_s", "Isolation Forest and classification"),
        ("spectral_and_inference_s", "Spectral + inference total"),
        ("vectorization_s", "Morphology and polygon export"),
        ("export_s", "GeoJSON and HTML report writing"),
        ("pipeline_s", "Total pipeline"),
    ]
    for key, label in labels:
        if key in t:
            rows.append(f"| {label} | {t[key]:.3f} s |")
    rows.extend(
        [
            f"| Spectral + inference throughput | {record['throughput']['valid_pixels_per_s']:,.0f} valid pixels/s |",
            f"| Anomalies detected | {record['anomalies_detected']} |",
            f"| Changed area | {record['changed_area_ha']:,.2f} ha |",
        ]
    )
    return "\n".join(["| Metric | Result |", "| --- | ---: |", *rows])
