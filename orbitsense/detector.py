"""Hybrid spectral and Isolation Forest change detection."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import shapely
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from scipy import ndimage
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from sklearn.ensemble import IsolationForest

from .spectral import INDEX_NAMES, compute_changes
from .stac import BANDS, OrbitSenseError, Scene

CLASSES = (
    "construction_or_clearing",
    "vegetation_loss",
    "water_change",
    "thermal_or_burn_disturbance",
    "surface_anomaly",
)


@dataclass
class DetectorConfig:
    min_area_ha: float = 0.5
    sensitivity: float = 1.0
    contamination: float = 0.1
    n_estimators: int = 100
    max_samples: int = 4096
    random_state: int = 42
    morphology: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_area_ha) or self.min_area_ha < 0:
            raise ValueError("Minimum area must be a non-negative number")
        if not math.isfinite(self.sensitivity) or not 0.25 <= self.sensitivity <= 4:
            raise ValueError("Sensitivity must be between 0.25 and 4")
        if not 0 < self.contamination <= 0.5:
            raise ValueError("Contamination must be in (0, 0.5]")
        if self.n_estimators < 1 or self.max_samples < 2:
            raise ValueError("Invalid Isolation Forest settings")


@dataclass
class DetectionResult:
    geojson: dict[str, Any]
    mask: np.ndarray
    labels: np.ndarray
    severity: np.ndarray
    timings: dict[str, float] = field(default_factory=dict)


def classify_pixels(ch: dict[str, np.ndarray]) -> np.ndarray:
    """Assign heuristic land-cover change classes; later assignments have lower priority."""
    dvi, dbi = ch["delta_ndvi"], ch["delta_ndbi"]
    dwi, dbr = ch["delta_ndwi"], ch["delta_nbr"]
    v = ch["vectors"]
    red = v[BANDS.index("B04")]
    nir = v[BANDS.index("B08")]
    swir1 = v[BANDS.index("B11")]
    swir2 = v[BANDS.index("B12")]

    water = (np.abs(dwi) >= 0.15) & (
        ((ch["ndwi_after"] > 0) & (ch["ndwi_before"] <= 0.05))
        | ((ch["ndwi_before"] > 0) & (ch["ndwi_after"] <= 0.05))
    )
    burn = (dbr <= -0.30) & (swir2 >= 0.08) & (nir < -0.08) & (red <= 0.06)
    construction = ((dbi >= 0.10) & ((dvi <= -0.12) | ((red >= 0.04) & (swir1 >= 0.04)))) | (
        # Bare or arid surfaces: new pads and structures brighten red and SWIR.
        (ch["ndvi_before"] < 0.30) & (red >= 0.06) & (swir1 >= 0.05) & (dbi >= 0.03)
    )
    # Arid land can become brighter or darker when graded or covered by structures.
    arid_disturbance = (
        (ch["ndvi_before"] < 0.25)
        & (ch["ndvi_after"] < 0.25)
        & (dvi < 0.10)
        & (ch["cva"] >= 0.12)
        & (np.abs(swir1) >= 0.04)
        & ((ch["ndwi_before"] <= 0) | (ch["ndwi_after"] <= 0))
    )
    construction |= arid_disturbance
    vegetation = (dvi <= -0.12) & (ch["ndvi_before"] >= 0.20)

    classes = np.full(dvi.shape, 5, dtype=np.uint8)
    classes[vegetation] = 2
    classes[construction] = 1
    classes[burn] = 4
    classes[water] = 3
    classes[~ch["valid"]] = 0
    return classes


def _round_coords(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        if value and isinstance(value[0], (float, int)):
            return [round(float(value[0]), 7), round(float(value[1]), 7)]
        return [_round_coords(v) for v in value]
    return value


def detect(before: Scene, after: Scene, config: DetectorConfig | None = None) -> DetectionResult:
    cfg = config or DetectorConfig()
    start = time.perf_counter()
    ch = compute_changes(before, after)
    valid = ch["valid"]
    count = int(valid.sum())
    if count == 0:
        raise OrbitSenseError("No cloud-free pixels are shared by the two scenes")
    spectral_time = time.perf_counter() - start

    start = time.perf_counter()
    scales = np.array([0.15, 0.15, 0.15, 0.18, 0.12], dtype=np.float32)
    names = [f"delta_{n}" for n in INDEX_NAMES] + ["cva"]
    features = np.column_stack([ch[n][valid] for n in names]).astype(np.float32)
    normalized = features / scales
    strength_values = np.max(np.abs(normalized), axis=1) * cfg.sensitivity

    rng = np.random.default_rng(cfg.random_state)
    fit_size = min(count, 50_000)
    fit_idx = (
        rng.choice(count, size=fit_size, replace=False) if fit_size < count else np.arange(count)
    )
    forest = IsolationForest(
        n_estimators=cfg.n_estimators,
        max_samples=min(cfg.max_samples, fit_size),
        contamination=cfg.contamination,
        random_state=cfg.random_state,
        n_jobs=-1,
    )
    forest.fit(normalized[fit_idx])
    forest_scores = np.empty(count, dtype=np.float32)
    for offset in range(0, count, 100_000):
        chunk = normalized[offset : offset + 100_000]
        forest_scores[offset : offset + len(chunk)] = -forest.score_samples(chunk)

    threshold = float(-forest.offset_)
    anomalous = forest_scores >= threshold
    # Require a physically meaningful change. Very strong changes are retained even
    # when a large disturbed area is common enough to shift the forest distribution.
    detected_values = (
        ((strength_values >= 1.0) & anomalous)
        | (strength_values >= 1.5)
        | ((strength_values >= 0.8) & (forest_scores >= threshold + 0.08))
    )

    # Normalized indices are unstable over very dark water. Ignore negligible
    # absolute reflectance changes regardless of their index ratios.
    detected_values &= features[:, -1] * cfg.sensitivity >= 0.06

    forest_component = np.clip((forest_scores - 0.35) / 0.35, 0, 1)
    magnitude_component = 1 - np.exp(-np.maximum(strength_values, 0) / 2.5)
    severity_values = np.clip(100 * (0.75 * magnitude_component + 0.25 * forest_component), 0, 100)

    severity = np.zeros(valid.shape, dtype=np.float32)
    severity[valid] = severity_values
    anomaly = np.zeros(valid.shape, dtype=np.float32)
    anomaly[valid] = forest_scores
    raw_mask = np.zeros(valid.shape, dtype=bool)
    raw_mask[valid] = detected_values
    classes = classify_pixels(ch)
    inference_time = time.perf_counter() - start

    start = time.perf_counter()
    mask = raw_mask.copy()
    if cfg.morphology:
        cross = ndimage.generate_binary_structure(2, 1)
        mask = ndimage.binary_opening(mask, structure=cross)
        mask = ndimage.binary_closing(mask, structure=cross)
        mask &= valid

    transformer = Transformer.from_crs(before.grid.crs, "EPSG:4326", always_xy=True)

    def to_wgs84(coords: np.ndarray) -> np.ndarray:
        x, y = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack((x, y))

    connectivity = np.ones((3, 3), dtype=np.uint8)
    labels = np.zeros(valid.shape, dtype=np.int32)
    kept = np.zeros(valid.shape, dtype=bool)
    features_out: list[dict[str, Any]] = []
    pixel_ha = before.grid.pixel_area_ha
    next_id = 1

    # Label each change class separately so adjacent, different disturbances stay distinct.
    for class_id, class_name in enumerate(CLASSES, start=1):
        components, n = ndimage.label(mask & (classes == class_id), structure=connectivity)
        if n == 0:
            continue
        counts = np.bincount(components.ravel(), minlength=n + 1)
        slices = ndimage.find_objects(components)
        for component_id, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            pixels = int(counts[component_id])
            area = pixels * pixel_ha
            if area < cfg.min_area_ha:
                continue
            local = components[sl] == component_id
            row0, col0 = sl[0].start, sl[1].start
            local_transform = window_transform(
                Window(col0, row0, local.shape[1], local.shape[0]), before.grid.transform
            )
            polygons = [
                shape(geom)
                for geom, value in shapes(
                    local.astype(np.uint8),
                    mask=local,
                    connectivity=8,
                    transform=local_transform,
                )
                if value == 1
            ]
            polygon = unary_union(polygons)
            geographic = shapely.transform(polygon, to_wgs84)
            if not geographic.is_valid:
                geographic = geographic.buffer(0)
            if isinstance(geographic, Polygon):
                geographic = orient(geographic, sign=1.0)
            elif isinstance(geographic, MultiPolygon):
                geographic = MultiPolygon([orient(p, sign=1.0) for p in geographic.geoms])
            else:
                continue

            labels[sl][local] = next_id
            kept[sl][local] = True
            mean_severity = float(severity[sl][local].mean())
            # Larger clusters receive a modest severity increase, capped at 100.
            score = min(100.0, mean_severity + min(10.0, 2.0 * math.log10(1 + area)))
            props: dict[str, Any] = {
                "id": next_id,
                "change_type": class_name,
                "area_ha": round(area, 4),
                "pixel_count": pixels,
                "severity": round(score, 2),
                "anomaly_score": round(float(anomaly[sl][local].mean()), 4),
            }
            for name in INDEX_NAMES:
                props[f"delta_{name}"] = round(float(ch[f"delta_{name}"][sl][local].mean()), 4)
            props["cva"] = round(float(ch["cva"][sl][local].mean()), 4)
            geometry = mapping(geographic)
            features_out.append(
                {
                    "type": "Feature",
                    "id": next_id,
                    "bbox": [round(float(x), 7) for x in geographic.bounds],
                    "geometry": {
                        "type": geometry["type"],
                        "coordinates": _round_coords(geometry["coordinates"]),
                    },
                    "properties": props,
                }
            )
            next_id += 1

    features_out.sort(key=lambda f: (-f["properties"]["severity"], -f["properties"]["area_ha"]))
    by_class = {
        name: {
            "count": sum(f["properties"]["change_type"] == name for f in features_out),
            "area_ha": round(
                sum(
                    f["properties"]["area_ha"]
                    for f in features_out
                    if f["properties"]["change_type"] == name
                ),
                4,
            ),
        }
        for name in CLASSES
    }
    collection = {
        "type": "FeatureCollection",
        "bbox": [round(float(x), 7) for x in before.bbox],
        "features": features_out,
        "properties": {
            "before": before.metadata,
            "after": after.metadata,
            "crs": before.grid.crs.to_string(),
            "resolution_m": abs(float(before.grid.transform.a)),
            "grid_shape": list(before.grid.shape),
            "valid_pixels": count,
            "total_pixels": int(valid.size),
            "valid_fraction": round(count / valid.size, 4),
            "anomaly_count": len(features_out),
            "changed_area_ha": round(sum(f["properties"]["area_ha"] for f in features_out), 4),
            "by_class": by_class,
            "config": asdict(cfg),
        },
    }
    post_time = time.perf_counter() - start
    return DetectionResult(
        geojson=collection,
        mask=kept,
        labels=labels,
        severity=severity,
        timings={
            "spectral_s": spectral_time,
            "inference_s": inference_time,
            "vectorization_s": post_time,
        },
    )
