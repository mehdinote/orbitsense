import copy

import numpy as np
import pytest
import rasterio
import requests
from rasterio.transform import Affine
from rasterio.warp import transform_bounds
from shapely.geometry import box, mapping

from orbitsense import stac


def make_item(pair, tmp_path=None, index=0):
    scene = pair[index]
    item = {
        "id": f"scene-{index}",
        "collection": "sentinel-2-l2a",
        "geometry": mapping(box(*scene.bbox).buffer(0.01)),
        "properties": {
            "datetime": scene.metadata["datetime"],
            "eo:cloud_cover": 5.0,
            "earthsearch:boa_offset_applied": True,
        },
        "assets": {},
    }
    for band in (*stac.BANDS, "SCL"):
        key = "scl" if band == "SCL" else stac.BAND_ASSETS[band]
        href = f"https://example.com/{index}/{band}.tif"
        if tmp_path is not None:
            path = tmp_path / f"{index}-{band}.tif"
            if band == "SCL":
                data = scene.scl
            else:
                data = np.rint(scene.bands[band] * 10000).astype(np.uint16)
                data[data == 0] = 1
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                width=scene.grid.width,
                height=scene.grid.height,
                count=1,
                dtype=data.dtype,
                crs=scene.grid.crs,
                transform=scene.grid.transform,
                nodata=0,
            ) as dst:
                dst.write(data, 1)
            href = str(path)
        item["assets"][key] = {
            "href": href,
            "raster:bands": [{"nodata": 0, "scale": 0.0001, "offset": -0.1}],
        }
    return item


class Response:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


class Session:
    def __init__(self, pages):
        self.pages = list(pages)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, copy.deepcopy(kwargs)))
        return Response(self.pages.pop(0))


@pytest.mark.parametrize(
    "bbox",
    [
        [0, 0, 0, 1],
        [10, 0, 5, 1],
        [0, -90, 1, 0],
        [0, 0, 1],
        [0, 0, float("nan"), 1],
        [0, 0, 10, 10],
        ["a", 0, 1, 2],
    ],
)
def test_invalid_bbox(bbox):
    with pytest.raises(ValueError):
        stac.validate_bbox(bbox)


def test_intervals():
    assert stac.parse_interval("2025-08-01") == ("2025-08-01T00:00:00Z/2025-08-01T23:59:59Z")
    assert stac.parse_interval("2025-08-01/2025-08-31").endswith("2025-08-31T23:59:59Z")
    with pytest.raises(ValueError):
        stac.parse_interval("2025-09-01/2025-08-01")
    with pytest.raises(ValueError):
        stac.parse_interval("yesterday")


def test_grid_and_limits():
    grid = stac.make_grid((35.25, 27.89, 35.33, 27.96), 20)
    assert grid.crs.to_epsg() == 32636
    assert grid.pixel_area_ha == pytest.approx(0.04)
    south = stac.make_grid((18.4, -34.0, 18.42, -33.98), 10)
    assert south.crs.to_epsg() == 32734
    with pytest.raises(ValueError, match="limit"):
        stac.make_grid((35, 27, 36, 28), 10)
    with pytest.raises(ValueError):
        stac.make_grid((35, 27, 35.1, 27.1), 5)


def test_search_pagination_and_cloud_filter(pair):
    first = make_item(pair)
    cloudy = copy.deepcopy(first)
    cloudy["id"] = "cloudy"
    cloudy["properties"]["eo:cloud_cover"] = 80
    second = copy.deepcopy(first)
    second["id"] = "second"
    incomplete = copy.deepcopy(first)
    incomplete["id"] = "incomplete"
    del incomplete["assets"]["scl"]
    session = Session(
        [
            {
                "features": [first, cloudy, incomplete],
                "links": [
                    {
                        "rel": "next",
                        "href": stac.STAC_URL + "/search",
                        "method": "POST",
                        "body": {"next": "token"},
                        "merge": True,
                    }
                ],
            },
            {"features": [first, second], "links": []},
        ]
    )
    client = stac.EarthSearch(session=session)
    result = client.search(pair[0].bbox, "2024-07-01/2024-07-31", max_cloud=20)
    assert [item["id"] for item in result] == ["scene-0", "second"]
    body = session.calls[0][2]["json"]
    assert body["collections"] == ["sentinel-2-l2a"]
    assert body["query"] == {"eo:cloud_cover": {"lte": 20}}
    assert session.calls[1][2]["json"]["next"] == "token"
    assert session.calls[1][2]["json"]["bbox"] == list(pair[0].bbox)


def test_search_network_error(pair):
    class Broken:
        def request(self, *args, **kwargs):
            raise requests.ConnectionError("offline")

    with pytest.raises(stac.OrbitSenseError, match="STAC search failed"):
        stac.EarthSearch(session=Broken()).search(pair[0].bbox, "2025-01-01")


def test_calibration(pair):
    item = make_item(pair)
    assert stac.calibration(item, "B02") == (0.0001, 0.0)
    item["properties"]["earthsearch:boa_offset_applied"] = False
    assert stac.calibration(item, "B02") == (0.0001, -0.1)
    del item["assets"]["blue"]["raster:bands"]
    item["properties"]["s2:processing_baseline"] = "05.00"
    assert stac.calibration(item, "B02") == (0.0001, -0.1)


def test_windowed_read_and_reprojection(pair, tmp_path):
    item = make_item(pair, tmp_path)
    scene = pair[0]
    loaded = stac.read_scene(item, scene.grid, scene.bbox)
    for band in stac.BANDS:
        np.testing.assert_allclose(
            loaded.bands[band][2:-2, 2:-2], scene.bands[band][2:-2, 2:-2], atol=0.0002
        )
    assert set(np.unique(loaded.scl)).issubset(set(np.unique(scene.scl)) | {0})

    # A different CRS must still align to the same geographic area.
    from rasterio.crs import CRS

    crs = CRS.from_epsg(3857)
    bounds = transform_bounds(scene.grid.crs, crs, *scene.grid.bounds)
    width = height = 64
    transform = Affine(
        (bounds[2] - bounds[0]) / width,
        0,
        bounds[0],
        0,
        -(bounds[3] - bounds[1]) / height,
        bounds[3],
    )
    target = stac.Grid(crs, transform, width, height)
    scl = stac.read_window(item["assets"]["scl"]["href"], target, categorical=True)
    assert np.count_nonzero(scl) > 3000
    assert set(np.unique(scl)).issubset({0, 4})


def test_read_is_windowed(pair, tmp_path, monkeypatch):
    item = make_item(pair, tmp_path)
    scene = pair[0]
    g = scene.grid
    sub = stac.Grid(
        g.crs,
        Affine(
            g.transform.a,
            0,
            g.transform.c + 20 * g.transform.a,
            0,
            g.transform.e,
            g.transform.f + 20 * g.transform.e,
        ),
        10,
        10,
    )
    original = rasterio.open
    windows = []

    class Wrapper:
        def __init__(self, *args, **kwargs):
            self.src = original(*args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.src.close()

        def __getattr__(self, name):
            return getattr(self.src, name)

        def read(self, *args, **kwargs):
            windows.append(kwargs.get("window"))
            return self.src.read(*args, **kwargs)

    monkeypatch.setattr(stac.rasterio, "open", Wrapper)
    data = stac.read_window(item["assets"]["red"]["href"], sub)
    assert data.shape == (10, 10)
    assert windows[0].width <= 15 and windows[0].height <= 15


def test_nodata_preserved(pair, tmp_path):
    item = make_item(pair, tmp_path)
    with rasterio.open(item["assets"]["red"]["href"], "r+") as dst:
        data = dst.read(1)
        data[10, 10] = 0
        dst.write(data, 1)
    loaded = stac.read_scene(item, pair[0].grid, pair[0].bbox)
    assert np.isnan(loaded.bands["B04"][10, 10])


def test_load_pair_local_files(pair, tmp_path):
    items = [make_item(pair, tmp_path, i) for i in range(2)]

    class Client:
        def search(self, bbox, interval, max_cloud):
            return [items[0 if interval.startswith("2024") else 1]]

    result = stac.load_pair(pair[0].bbox, "2024-07-01", "2025-07-01", client=Client())
    assert result.before.grid == result.after.grid
    assert result.before.metadata["id"] == "scene-0"
    assert result.after.metadata["id"] == "scene-1"
    assert set(result.timings) == {"stac_search_s", "cog_read_s"}


def test_no_scenes_does_not_fall_back(pair):
    class Client:
        def search(self, *args):
            return []

    with pytest.raises(stac.OrbitSenseError, match="No Sentinel-2 scenes"):
        stac.load_pair(pair[0].bbox, "2024-07-01", "2025-07-01", client=Client())


def test_synthetic_determinism():
    a, b = stac.synthetic_pair(seed=7)
    c, d = stac.synthetic_pair(seed=7)
    e, _ = stac.synthetic_pair(seed=8)
    for band in stac.BANDS:
        np.testing.assert_array_equal(a.bands[band], c.bands[band])
        np.testing.assert_array_equal(b.bands[band], d.bands[band])
    assert not np.array_equal(a.bands["B02"], e.bands["B02"])
    with pytest.raises(ValueError):
        stac.synthetic_pair(size=10)
