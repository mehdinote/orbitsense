"""Cloud masking and vectorized surface-reflectance indices."""

from __future__ import annotations

import numpy as np

from .stac import BANDS, Scene

# 0: no data, 1: saturated/defective, 3: cloud shadow, 8-9: clouds,
# 10: thin cirrus, 11: snow/ice.
INVALID_SCL = (0, 1, 3, 8, 9, 10, 11)
INDEX_NAMES = ("ndvi", "ndbi", "ndwi", "nbr")


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    numerator = a - b
    denominator = a + b
    out = np.full(np.broadcast_shapes(a.shape, b.shape), np.nan, dtype=np.float32)
    np.divide(
        numerator,
        denominator,
        out=out,
        where=np.isfinite(denominator) & (np.abs(denominator) > 1e-6),
    )
    return out


def valid_mask(scene: Scene) -> np.ndarray:
    """True for usable pixels; clouds, shadows, cirrus, snow and defects are excluded."""
    mask = ~np.isin(scene.scl, INVALID_SCL)
    for band in BANDS:
        values = scene.bands[band]
        mask &= np.isfinite(values) & (values >= 0)
    return mask


def spectral_indices(scene: Scene, mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
    b = scene.bands
    indices = {
        "ndvi": normalized_difference(b["B08"], b["B04"]),
        "ndbi": normalized_difference(b["B11"], b["B08"]),
        "ndwi": normalized_difference(b["B03"], b["B08"]),
        "nbr": normalized_difference(b["B08"], b["B12"]),
    }
    valid = valid_mask(scene) if mask is None else mask
    for value in indices.values():
        value[~valid] = np.nan
    return indices


def change_vectors(
    before: Scene, after: Scene, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-band reflectance differences (after - before) and Euclidean magnitude."""
    validate_pair(before, after)
    valid = (valid_mask(before) & valid_mask(after)) if mask is None else mask
    vectors = np.stack([after.bands[b] - before.bands[b] for b in BANDS]).astype(np.float32)
    vectors[:, ~valid] = np.nan
    magnitude = np.sqrt(np.sum(vectors * vectors, axis=0)).astype(np.float32)
    return vectors, magnitude


def validate_pair(before: Scene, after: Scene) -> None:
    if before.grid != after.grid:
        raise ValueError("Scenes must be aligned to the same grid")
    for scene in (before, after):
        if scene.scl.shape != scene.grid.shape:
            raise ValueError("Scene classification shape does not match the grid")
        for band in BANDS:
            if band not in scene.bands or scene.bands[band].shape != scene.grid.shape:
                raise ValueError(f"Missing or misaligned band {band}")


def compute_changes(before: Scene, after: Scene) -> dict[str, np.ndarray]:
    validate_pair(before, after)
    valid = valid_mask(before) & valid_mask(after)
    i0 = spectral_indices(before, valid)
    i1 = spectral_indices(after, valid)
    vectors, magnitude = change_vectors(before, after, valid)
    result: dict[str, np.ndarray] = {}
    for name in INDEX_NAMES:
        result[f"{name}_before"] = i0[name]
        result[f"{name}_after"] = i1[name]
        delta = i1[name] - i0[name]
        result[f"delta_{name}"] = delta
        valid &= np.isfinite(delta)
    valid &= np.isfinite(magnitude)
    result["valid"] = valid
    result["cva"] = np.where(valid, magnitude, np.nan).astype(np.float32)
    result["vectors"] = vectors
    for name in INDEX_NAMES:
        for key in (f"{name}_before", f"{name}_after", f"delta_{name}"):
            result[key][~valid] = np.nan
    return result
