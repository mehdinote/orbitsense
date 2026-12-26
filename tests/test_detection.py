import copy
import json

import numpy as np
import pytest
from shapely.geometry import shape

from orbitsense.detector import CLASSES, DetectorConfig, detect
from orbitsense.spectral import (
    INVALID_SCL,
    change_vectors,
    compute_changes,
    normalized_difference,
    spectral_indices,
    valid_mask,
)
from orbitsense.stac import OrbitSenseError


def test_indices(pair):
    before, _ = pair
    idx = spectral_indices(before)
    b = before.bands
    expected = {
        "ndvi": (b["B08"] - b["B04"]) / (b["B08"] + b["B04"]),
        "ndbi": (b["B11"] - b["B08"]) / (b["B11"] + b["B08"]),
        "ndwi": (b["B03"] - b["B08"]) / (b["B03"] + b["B08"]),
        "nbr": (b["B08"] - b["B12"]) / (b["B08"] + b["B12"]),
    }
    for name, values in expected.items():
        np.testing.assert_allclose(idx[name][1:], values[1:], rtol=1e-5, atol=1e-6)
        assert np.isnan(idx[name][0]).all()


def test_zero_denominator():
    result = normalized_difference(np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    assert np.isnan(result[0])
    assert result[1] == 1


@pytest.mark.parametrize("cls", INVALID_SCL)
def test_cloud_mask(pair, cls):
    before, after = pair
    before.scl[5, 5] = cls
    assert not valid_mask(before)[5, 5]
    assert not compute_changes(before, after)["valid"][5, 5]


def test_nonfinite_mask_and_cva(pair):
    before, after = pair
    after.bands["B02"][5, 5] = np.nan
    vectors, magnitude = change_vectors(before, after)
    assert vectors.shape == (6, 128, 128)
    assert np.isnan(magnitude[5, 5])
    expected = np.sqrt(
        sum((after.bands[b][20, 20] - before.bands[b][20, 20]) ** 2 for b in before.bands)
    )
    assert magnitude[20, 20] == pytest.approx(expected, rel=1e-5)


def test_detects_all_synthetic_classes(pair):
    before, after = pair
    result = detect(before, after)
    features = result.geojson["features"]
    assert {f["properties"]["change_type"] for f in features} == set(CLASSES)
    assert len(features) == 5
    invalid = ~(valid_mask(before) & valid_mask(after))
    assert not result.mask[invalid].any()
    assert not result.mask[64, int(0.8 * 128)]


def test_geojson_geometry_and_area(pair):
    before, after = pair
    result = detect(before, after)
    data = json.loads(json.dumps(result.geojson, allow_nan=False))
    assert data["type"] == "FeatureCollection"
    west, south, east, north = before.bbox
    for f in data["features"]:
        geom = shape(f["geometry"])
        assert geom.is_valid and not geom.is_empty
        assert geom.geom_type in {"Polygon", "MultiPolygon"}
        x0, y0, x1, y1 = geom.bounds
        assert west - 1e-5 <= x0 <= x1 <= east + 1e-5
        assert south - 1e-5 <= y0 <= y1 <= north + 1e-5
        p = f["properties"]
        assert 0 <= p["severity"] <= 100
        assert p["area_ha"] == pytest.approx(p["pixel_count"] * 0.04)
    severities = [f["properties"]["severity"] for f in data["features"]]
    assert severities == sorted(severities, reverse=True)


def test_minimum_area(pair):
    result = detect(*pair, DetectorConfig(min_area_ha=26))
    assert result.geojson["features"]
    assert all(f["properties"]["area_ha"] >= 26 for f in result.geojson["features"])
    empty = detect(*pair, DetectorConfig(min_area_ha=1000))
    assert empty.geojson["features"] == []
    assert not empty.mask.any()


def test_unchanged_scene(pair):
    before, _ = pair
    result = detect(before, copy.deepcopy(before))
    assert result.geojson["features"] == []


def test_all_masked(pair):
    before, after = pair
    after.scl[:] = 9
    with pytest.raises(OrbitSenseError, match="No cloud-free"):
        detect(before, after)


def test_mismatched_grids(pair):
    from orbitsense.stac import synthetic_pair

    with pytest.raises(ValueError, match="same grid"):
        detect(pair[0], synthetic_pair(size=64)[1])


def test_deterministic_detection(pair):
    assert detect(*pair).geojson == detect(*pair).geojson


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_area_ha": -1},
        {"sensitivity": 0},
        {"sensitivity": float("nan")},
        {"contamination": 0},
        {"n_estimators": 0},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        DetectorConfig(**kwargs)
