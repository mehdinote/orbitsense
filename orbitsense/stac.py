"""Search public Sentinel-2 L2A scenes and read aligned COG windows."""

from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any
from urllib.parse import urljoin, urlparse

import numpy as np
import rasterio
import requests
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine, array_bounds, from_origin
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from requests.adapters import HTTPAdapter
from shapely.geometry import box, shape
from urllib3.util.retry import Retry

STAC_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"
BAND_ASSETS = {
    "B02": "blue",
    "B03": "green",
    "B04": "red",
    "B08": "nir",
    "B11": "swir16",
    "B12": "swir22",
}
BANDS = tuple(BAND_ASSETS)
BBox = tuple[float, float, float, float]
GDAL_OPTIONS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "GDAL_HTTP_TIMEOUT": "60",
    "GDAL_CACHEMAX": 128,
}


# GDAL reprojection of in-memory arrays is serialized; remote reads remain parallel.
REPROJECTION_LOCK = threading.RLock()


class OrbitSenseError(RuntimeError):
    """An ingestion or analysis error that can be reported to the user."""


@dataclass(frozen=True)
class Grid:
    crs: CRS
    transform: Affine
    width: int
    height: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return array_bounds(self.height, self.width, self.transform)

    @property
    def pixel_area_ha(self) -> float:
        t = self.transform
        return abs(t.a * t.e - t.b * t.d) / 10_000


@dataclass
class Scene:
    bands: dict[str, np.ndarray]
    scl: np.ndarray
    grid: Grid
    bbox: BBox
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_bbox(bbox: Any) -> BBox:
    try:
        values = tuple(float(v) for v in bbox)
    except (TypeError, ValueError) as exc:
        raise ValueError("Bounding box must contain four numbers: west,south,east,north") from exc
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        raise ValueError("Bounding box must contain four finite numbers: west,south,east,north")
    west, south, east, north = values
    if not (-180 <= west < east <= 180 and -80 <= south < north <= 84):
        raise ValueError(
            "Bounding box must satisfy -180 <= west < east <= 180 and "
            "-80 <= south < north <= 84 (UTM coverage; no antimeridian crossing)"
        )
    if east - west > 3 or north - south > 3:
        raise ValueError("Bounding box is too large; split it into regions under 3 degrees")
    return west, south, east, north


def make_grid(bbox: BBox, resolution: float = 20.0, max_pixels: int = 4_000_000) -> Grid:
    """Create a metric UTM grid covering the requested WGS84 bounding box."""
    west, south, east, north = validate_bbox(bbox)
    if not math.isfinite(resolution) or resolution < 10:
        raise ValueError("Resolution must be at least 10 meters")
    lon, lat = (west + east) / 2, (south + north) / 2
    zone = min(60, max(1, int((lon + 180) // 6) + 1))
    crs = CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)
    left, bottom, right, top = transform_bounds(
        "EPSG:4326", crs, west, south, east, north, densify_pts=21
    )
    left = math.floor(left / resolution) * resolution
    bottom = math.floor(bottom / resolution) * resolution
    right = math.ceil(right / resolution) * resolution
    top = math.ceil(top / resolution) * resolution
    width = max(1, round((right - left) / resolution))
    height = max(1, round((top - bottom) / resolution))
    if width * height > max_pixels:
        raise ValueError(
            f"Grid has {width * height:,} pixels; limit is {max_pixels:,}. "
            "Use a smaller bounding box or a coarser resolution."
        )
    return Grid(crs, from_origin(left, top, resolution, resolution), width, height)


def parse_interval(value: str) -> str:
    """Accept a single UTC day or an inclusive start/end interval."""
    parts = value.replace(",", "/").split("/")
    if len(parts) == 1:
        parts *= 2
    if len(parts) != 2:
        raise ValueError("Date range must be YYYY-MM-DD or YYYY-MM-DD/YYYY-MM-DD")

    def parse(part: str, end: bool) -> datetime:
        try:
            if len(part) == 10:
                d = date.fromisoformat(part)
                return datetime(
                    d.year,
                    d.month,
                    d.day,
                    23 if end else 0,
                    59 if end else 0,
                    59 if end else 0,
                    tzinfo=timezone.utc,
                )
            dt = datetime.fromisoformat(part.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Invalid date: {part!r}") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    start, end = parse(parts[0].strip(), False), parse(parts[1].strip(), True)
    if start > end:
        raise ValueError("Date range start must not be after its end")
    return start.strftime("%Y-%m-%dT%H:%M:%SZ") + "/" + end.strftime("%Y-%m-%dT%H:%M:%SZ")


def asset_href(item: dict[str, Any], band: str) -> str:
    assets = item.get("assets", {})
    key = "scl" if band == "SCL" else BAND_ASSETS[band]
    asset = assets.get(key) or assets.get(band) or assets.get(band.lower())
    if not asset or not asset.get("href"):
        raise OrbitSenseError(f"Scene {item.get('id', '?')} is missing band {band}")
    href = str(asset["href"])
    if href.startswith("s3://sentinel-cogs/"):
        href = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/" + href.split("/", 3)[3]
    return href


def calibration(item: dict[str, Any], band: str) -> tuple[float, float]:
    """Return reflectance scale and offset without applying an existing offset twice."""
    assets = item.get("assets", {})
    asset = assets.get(BAND_ASSETS[band]) or assets.get(band) or assets.get(band.lower()) or {}
    props = item.get("properties", {})
    raster = (asset.get("raster:bands") or [{}])[0]
    scale = float(raster.get("scale", 0.0001))
    if "offset" in raster:
        offset = float(raster["offset"])
    else:
        baseline = float(props.get("s2:processing_baseline") or 0)
        offset = -0.1 if baseline >= 4 else 0.0
    if props.get("earthsearch:boa_offset_applied") is True:
        offset = 0.0
    return scale, offset


class EarthSearch:
    def __init__(
        self, url: str = STAC_URL, timeout: float = 30.0, session: requests.Session | None = None
    ):
        self.url = url.rstrip("/")
        self.timeout = timeout
        if session is None:
            session = requests.Session()
            retry = Retry(
                total=3,
                backoff_factor=0.5,
                status_forcelist=(429, 500, 502, 503, 504),
                allowed_methods=frozenset({"GET", "POST"}),
            )
            session.mount("https://", HTTPAdapter(max_retries=retry))
            session.headers.update({"User-Agent": "orbitsense/0.1.0"})
        self.session = session

    def search(
        self, bbox: BBox, interval: str, max_cloud: float = 20.0, max_items: int = 200
    ) -> list[dict[str, Any]]:
        bbox = validate_bbox(bbox)
        if not math.isfinite(max_cloud) or not 0 <= max_cloud <= 100:
            raise ValueError("Maximum cloud cover must be between 0 and 100")
        if max_items < 1:
            raise ValueError("max_items must be positive")
        body: dict[str, Any] | None = {
            "collections": [COLLECTION],
            "bbox": list(bbox),
            "datetime": parse_interval(interval),
            "limit": min(100, max_items),
            "query": {"eo:cloud_cover": {"lte": max_cloud}},
        }
        url = self.url + "/search"
        method = "POST"
        items: dict[str, dict[str, Any]] = {}
        seen: set[str] = set()
        origin = urlparse(self.url)
        while True:
            try:
                response = self.session.request(
                    method, url, json=body if method == "POST" else None, timeout=self.timeout
                )
                response.raise_for_status()
                page = response.json()
            except (requests.RequestException, ValueError) as exc:
                raise OrbitSenseError(f"STAC search failed: {exc}") from exc
            for item in page.get("features", []):
                cloud = item.get("properties", {}).get("eo:cloud_cover")
                if cloud is None or float(cloud) > max_cloud:
                    continue
                try:
                    for band in (*BANDS, "SCL"):
                        asset_href(item, band)
                except OrbitSenseError:
                    continue
                items.setdefault(item["id"], item)
                if len(items) >= max_items:
                    return list(items.values())
            link = next(
                (entry for entry in page.get("links", []) if entry.get("rel") == "next"), None
            )
            if not link or not page.get("features"):
                break
            next_url = urljoin(url, link["href"])
            parsed = urlparse(next_url)
            if (parsed.scheme, parsed.netloc) != (origin.scheme, origin.netloc):
                raise OrbitSenseError("STAC pagination returned an unexpected host")
            method = link.get("method", "GET").upper()
            if method == "POST":
                body = (
                    {**(body or {}), **link.get("body", {})}
                    if link.get("merge")
                    else dict(link.get("body", {}))
                )
            else:
                body = None
            url = next_url
            token = repr((url, method, body))
            if token in seen:
                break
            seen.add(token)
        return list(items.values())


def read_window(
    href: str, grid: Grid, *, categorical: bool = False, nodata: float | None = 0
) -> np.ndarray:
    """Read only the source window intersecting the grid and align it to that grid."""
    with rasterio.Env(**GDAL_OPTIONS), rasterio.open(href) as src:
        if src.crs is None:
            raise OrbitSenseError(f"Raster has no coordinate reference system: {href}")
        bounds = transform_bounds(grid.crs, src.crs, *grid.bounds, densify_pts=21)
        window = from_bounds(*bounds, transform=src.transform)
        c0 = max(0, math.floor(window.col_off) - 2)
        r0 = max(0, math.floor(window.row_off) - 2)
        c1 = min(src.width, math.ceil(window.col_off + window.width) + 2)
        r1 = min(src.height, math.ceil(window.row_off + window.height) + 2)
        fill = 0 if nodata is None else nodata
        dtype = np.uint8 if categorical else np.float32
        destination = np.full(grid.shape, fill, dtype=dtype)
        if c1 <= c0 or r1 <= r0:
            return destination
        win = Window(c0, r0, c1 - c0, r1 - r0)
        source_transform = src.window_transform(win)

        # Let GDAL use COG overviews when the output grid is substantially coarser.
        ratio = int(abs(grid.transform.a) // max(abs(src.transform.a), 1e-9))
        out_h, out_w = r1 - r0, c1 - c0
        if ratio >= 2:
            out_h = max(1, math.ceil(out_h / ratio))
            out_w = max(1, math.ceil(out_w / ratio))
            t = source_transform
            sx, sy = (c1 - c0) / out_w, (r1 - r0) / out_h
            source_transform = Affine(t.a * sx, t.b * sy, t.c, t.d * sx, t.e * sy, t.f)
        resampling = Resampling.nearest if categorical else Resampling.bilinear
        data = src.read(
            1,
            window=win,
            out_shape=(out_h, out_w),
            resampling=Resampling.nearest
            if categorical
            else Resampling.average
            if ratio >= 2
            else Resampling.nearest,
        ).astype(dtype, copy=False)
        with REPROJECTION_LOCK:
            reproject(
                source=data,
                destination=destination,
                src_transform=source_transform,
                src_crs=src.crs,
                src_nodata=fill,
                dst_transform=grid.transform,
                dst_crs=grid.crs,
                dst_nodata=fill,
                resampling=resampling,
            )
        return destination


def _asset(item: dict[str, Any], band: str) -> dict[str, Any]:
    assets = item.get("assets", {})
    key = "scl" if band == "SCL" else BAND_ASSETS[band]
    return assets.get(key) or assets.get(band) or assets.get(band.lower()) or {}


def _nodata(item: dict[str, Any], band: str) -> float:
    raster = (_asset(item, band).get("raster:bands") or [{}])[0]
    value = raster.get("nodata", 0)
    return 0 if value is None else float(value)


def aoi_mask(grid: Grid, bbox: BBox) -> np.ndarray:
    """Mask pixels whose centers fall inside the requested WGS84 bounding box."""
    cols = np.arange(grid.width) + 0.5
    rows = np.arange(grid.height) + 0.5
    # Process in strips to limit temporary coordinate arrays.
    mask = np.empty(grid.shape, dtype=bool)
    west, south, east, north = bbox
    from pyproj import Transformer

    transformer = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    for start in range(0, grid.height, 256):
        rr, cc = np.meshgrid(rows[start : start + 256], cols, indexing="ij")
        x = grid.transform.c + cc * grid.transform.a
        y = grid.transform.f + rr * grid.transform.e
        lon, lat = transformer.transform(x, y)
        mask[start : start + 256] = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)
    return mask


def read_scl(item: dict[str, Any], grid: Grid, bbox: BBox) -> np.ndarray:
    scl = read_window(asset_href(item, "SCL"), grid, categorical=True, nodata=_nodata(item, "SCL"))
    scl[~aoi_mask(grid, bbox)] = 0
    return scl


def read_scene(
    item: dict[str, Any], grid: Grid, bbox: BBox, scl: np.ndarray | None = None, workers: int = 6
) -> Scene:
    def load(band: str) -> tuple[str, np.ndarray]:
        nodata = _nodata(item, band)
        raw = read_window(asset_href(item, band), grid, nodata=nodata)
        scale, offset = calibration(item, band)
        invalid = (raw == nodata) | ~np.isfinite(raw)
        reflectance = np.maximum(raw * scale + offset, 0).astype(np.float32)
        reflectance[invalid] = np.nan
        return band, reflectance

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            bands = dict(pool.map(load, BANDS))
        if scl is None:
            scl = read_scl(item, grid, bbox)
    except rasterio.errors.RasterioError as exc:
        raise OrbitSenseError(f"Failed to read scene {item.get('id')}: {exc}") from exc
    props = item.get("properties", {})
    return Scene(
        bands=bands,
        scl=scl,
        grid=grid,
        bbox=bbox,
        metadata={
            "id": item["id"],
            "datetime": props.get("datetime"),
            "cloud_cover": props.get("eo:cloud_cover"),
            "platform": props.get("platform"),
            "processing_baseline": props.get("s2:processing_baseline"),
            "collection": item.get("collection", COLLECTION),
            "synthetic": False,
        },
    )


def rank_scenes(items: list[dict[str, Any]], bbox: BBox) -> list[dict[str, Any]]:
    """Prefer full AOI coverage, then the lowest scene cloud cover."""
    area = box(*bbox)

    def key(item: dict[str, Any]) -> tuple[float, float, str]:
        geometry = item.get("geometry")
        coverage = 1.0
        if geometry:
            coverage = shape(geometry).intersection(area).area / area.area
        props = item.get("properties", {})
        return (-round(coverage, 3), float(props.get("eo:cloud_cover", 100)), item["id"])

    return sorted(items, key=key)


@dataclass
class ScenePair:
    before: Scene
    after: Scene
    timings: dict[str, float]


def load_pair(
    bbox: BBox,
    t0: str,
    t1: str,
    *,
    max_cloud: float = 20.0,
    resolution: float = 20.0,
    client: EarthSearch | None = None,
    max_candidates: int = 3,
) -> ScenePair:
    bbox = validate_bbox(bbox)
    grid = make_grid(bbox, resolution)
    first, second = parse_interval(t0), parse_interval(t1)
    if first.split("/")[0] >= second.split("/")[1]:
        raise ValueError("The baseline date range must precede the comparison date range")
    client = client or EarthSearch()

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(client.search, bbox, t0, max_cloud)
        f1 = pool.submit(client.search, bbox, t1, max_cloud)
        before_items, after_items = f0.result(), f1.result()
    search_time = time.perf_counter() - start
    for label, items, interval in (("baseline", before_items, t0), ("comparison", after_items, t1)):
        if not items:
            raise OrbitSenseError(
                f"No Sentinel-2 scenes found for {label} interval {interval} "
                f"with cloud cover <= {max_cloud:g}%. Widen the dates or raise --max-cloud."
            )

    start = time.perf_counter()
    inside = aoi_mask(grid, bbox)
    total = max(1, int(inside.sum()))

    def choose(items: list[dict[str, Any]]) -> Scene:
        candidates = rank_scenes(items, bbox)[:max_candidates]
        best: tuple[float, dict[str, Any], np.ndarray] | None = None
        errors: list[str] = []
        for item in candidates:
            try:
                scl = read_scl(item, grid, bbox)
            except (rasterio.errors.RasterioError, OrbitSenseError) as exc:
                errors.append(str(exc))
                continue
            valid = ~np.isin(scl, [0, 1, 3, 8, 9, 10, 11])
            fraction = float(valid.sum()) / total
            if best is None or fraction > best[0]:
                best = (fraction, item, scl)
            if fraction >= 0.95:
                break
        if best is None:
            raise OrbitSenseError("Unable to read any candidate scene: " + "; ".join(errors))
        return read_scene(best[1], grid, bbox, scl=best[2])

    with ThreadPoolExecutor(max_workers=2) as pool:
        p0 = pool.submit(choose, before_items)
        p1 = pool.submit(choose, after_items)
        before, after = p0.result(), p1.result()
    read_time = time.perf_counter() - start
    d0, d1 = before.metadata.get("datetime"), after.metadata.get("datetime")
    if d0 and d1 and d0 >= d1:
        raise OrbitSenseError("Selected baseline scene is not earlier than the comparison scene")
    return ScenePair(before, after, {"stac_search_s": search_time, "cog_read_s": read_time})


def synthetic_pair(
    size: int = 128, seed: int = 42, resolution: float = 20.0
) -> tuple[Scene, Scene]:
    """Create a deterministic offline scene pair with known surface changes."""
    if size < 32:
        raise ValueError("Synthetic scene size must be at least 32 pixels")
    rng = np.random.default_rng(seed)
    from pyproj import Transformer

    crs = CRS.from_epsg(32614)
    cx, cy = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(-102.07, 31.875)
    half = size * resolution / 2
    grid = Grid(crs, from_origin(cx - half, cy + half, resolution, resolution), size, size)
    bbox: BBox = tuple(transform_bounds(crs, "EPSG:4326", *grid.bounds))  # type: ignore[assignment]

    def put(stack: np.ndarray, region: tuple[slice, slice], values: list[float]) -> None:
        for i, value in enumerate(values):
            stack[(i, *region)] = value

    def region(r0: float, r1: float, c0: float, c1: float) -> tuple[slice, slice]:
        return (slice(int(r0 * size), int(r1 * size)), slice(int(c0 * size), int(c1 * size)))

    before = np.empty((6, size, size), dtype=np.float32)
    vegetation = [0.04, 0.08, 0.05, 0.45, 0.20, 0.10]
    put(before, (slice(None), slice(None)), vegetation)
    before += rng.normal(0, 0.006, before.shape).astype(np.float32)
    after = before + rng.normal(0, 0.006, before.shape).astype(np.float32)

    changes = [
        (region(0.10, 0.30, 0.10, 0.30), [0.16, 0.19, 0.23, 0.25, 0.38, 0.29]),  # construction
        (region(0.10, 0.30, 0.40, 0.60), [0.05, 0.09, 0.10, 0.32, 0.16, 0.09]),  # vegetation loss
        (region(0.10, 0.30, 0.70, 0.90), [0.08, 0.12, 0.07, 0.04, 0.02, 0.01]),  # water
        (region(0.50, 0.70, 0.10, 0.30), [0.03, 0.04, 0.05, 0.12, 0.30, 0.40]),  # burn
        (region(0.50, 0.70, 0.40, 0.60), [0.08, 0.16, 0.10, 0.90, 0.40, 0.20]),  # surface anomaly
    ]
    for reg, values in changes:
        put(after, reg, values)

    scl0 = np.full((size, size), 4, dtype=np.uint8)
    scl1 = scl0.copy()
    for cls, reg in [
        (9, region(0.78, 0.90, 0.08, 0.20)),
        (3, region(0.78, 0.90, 0.25, 0.37)),
        (8, region(0.78, 0.90, 0.42, 0.54)),
        (10, region(0.78, 0.90, 0.59, 0.71)),
        (11, region(0.78, 0.90, 0.76, 0.88)),
    ]:
        scl1[reg] = cls
        put(after, reg, [0.8, 0.8, 0.8, 0.8, 0.8, 0.8])
    scl0[0, :] = 0
    after[:, int(0.5 * size), int(0.8 * size)] = [0.3, 0.3, 0.3, 0.1, 0.4, 0.4]

    def make(stack: np.ndarray, scl: np.ndarray, label: str, when: str) -> Scene:
        return Scene(
            bands={b: np.clip(stack[i], 0, None).astype(np.float32) for i, b in enumerate(BANDS)},
            scl=scl,
            grid=grid,
            bbox=bbox,
            metadata={
                "id": f"synthetic-{label}",
                "datetime": when,
                "cloud_cover": 0.0,
                "collection": "synthetic",
                "synthetic": True,
            },
        )

    return (
        make(before, scl0, "before", "2024-07-01T00:00:00Z"),
        make(after, scl1, "after", "2025-07-01T00:00:00Z"),
    )
