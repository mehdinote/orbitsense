"""Export an interactive, self-contained Leaflet report."""

from __future__ import annotations

import base64
import html
import io
import json
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import calculate_default_transform, reproject, transform_bounds

from .spectral import valid_mask
from .stac import Scene


def _json_script(data: Any) -> str:
    return (
        json.dumps(data, allow_nan=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _overlay(scene: Scene) -> dict[str, Any]:
    """Render a true-color overlay in Web Mercator for Leaflet."""
    grid = scene.grid
    dst_transform, width, height = calculate_default_transform(
        grid.crs, "EPSG:3857", grid.width, grid.height, *grid.bounds
    )
    scale = max(width, height) / 1200
    if scale > 1:
        left, top = dst_transform.c, dst_transform.f
        right = left + dst_transform.a * width
        bottom = top + dst_transform.e * height
        width, height = max(1, round(width / scale)), max(1, round(height / scale))
        dst_transform = from_bounds(left, bottom, right, top, width, height)

    valid = valid_mask(scene)
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for channel, band in enumerate(("B04", "B03", "B02")):
        source = np.where(valid, scene.bands[band], np.nan).astype(np.float32)
        dest = np.full((height, width), np.nan, dtype=np.float32)
        reproject(
            source,
            dest,
            src_transform=grid.transform,
            src_crs=grid.crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs="EPSG:3857",
            dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )
        finite = np.isfinite(dest)
        stretched = np.sqrt(np.clip(np.nan_to_num(dest, nan=0) / 0.35, 0, 1))
        rgba[..., channel] = (stretched * 255).astype(np.uint8)
        if channel == 0:
            rgba[..., 3] = np.where(finite, 255, 0)

    left, top = dst_transform.c, dst_transform.f
    right = left + dst_transform.a * width
    bottom = top + dst_transform.e * height
    west, south, east, north = transform_bounds("EPSG:3857", "EPSG:4326", left, bottom, right, top)
    buffer = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG", optimize=True)
    return {
        "url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
        "bounds": [[south, west], [north, east]],
    }


def write_report(
    geojson: dict[str, Any],
    path: str | Path,
    *,
    before: Scene | None = None,
    after: Scene | None = None,
    title: str = "OrbitSense change report",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    assets = files("orbitsense").joinpath("assets")
    leaflet_js = assets.joinpath("leaflet.js").read_text(encoding="utf-8")
    leaflet_css = assets.joinpath("leaflet.css").read_text(encoding="utf-8")
    license_text = assets.joinpath("LEAFLET-LICENSE").read_text(encoding="utf-8")
    overlays: dict[str, Any] = {}
    if before is not None:
        overlays["before"] = _overlay(before)
    if after is not None:
        overlays["after"] = _overlay(after)

    replacements = {
        "@@TITLE@@": html.escape(title),
        "@@CSS@@": leaflet_css,
        "@@LEAFLET@@": leaflet_js.replace("</script", "<\\/script"),
        "@@LICENSE@@": license_text.replace("--", "- -"),
        "@@DATA@@": _json_script(geojson),
        "@@OVERLAYS@@": _json_script(overlays),
    }
    template = assets.joinpath("report.html").read_text(encoding="utf-8")
    # Single-pass replacement prevents content from being interpreted as another placeholder.
    import re

    rendered = re.sub(r"@@[A-Z]+@@", lambda m: replacements[m.group(0)], template)
    path.write_text(rendered, encoding="utf-8")
    return path
