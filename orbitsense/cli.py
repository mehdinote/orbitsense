"""Command-line interface for OrbitSense."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .benchmark import DEFAULT_BBOX, DEFAULT_T0, DEFAULT_T1, format_benchmark, run_benchmark
from .detector import DetectorConfig
from .pipeline import demo, scan
from .stac import BBox, OrbitSenseError, validate_bbox


def parse_bbox(values: Sequence[str]) -> BBox:
    parts: list[str] = []
    for value in values:
        parts.extend(value.split(","))
    return validate_bbox(parts)


def add_detection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--min-area",
        type=float,
        default=0.5,
        metavar="HA",
        help="minimum cluster area in hectares (default: 0.5)",
    )
    parser.add_argument(
        "--sensitivity",
        type=float,
        default=1.0,
        help="detection sensitivity, 0.25-4; higher finds smaller changes",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.1,
        help="expected Isolation Forest outlier fraction (default: 0.1)",
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")


def add_live_args(parser: argparse.ArgumentParser, required: bool) -> None:
    parser.add_argument(
        "--bbox",
        nargs="+",
        required=required,
        metavar="COORD",
        default=None if required else [",".join(map(str, DEFAULT_BBOX))],
        help="west,south,east,north in WGS84 degrees",
    )
    parser.add_argument(
        "--t0",
        required=required,
        default=None if required else DEFAULT_T0,
        help="baseline day or inclusive START/END date range",
    )
    parser.add_argument(
        "--t1",
        required=required,
        default=None if required else DEFAULT_T1,
        help="comparison day or inclusive START/END date range",
    )
    parser.add_argument(
        "--max-cloud",
        type=float,
        default=20.0,
        help="maximum scene cloud cover percentage (default: 20)",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=20.0,
        help="analysis grid resolution in meters (default: 20)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orbitsense",
        description="Detect land-surface changes in public Sentinel-2 imagery.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("scan", help="compare two periods over a bounding box")
    add_live_args(p, required=True)
    add_detection_args(p)
    p.add_argument("--out", type=Path, default=Path("outputs/scan"), help="output directory")
    p.add_argument("--no-report", action="store_true", help="write GeoJSON without an HTML map")

    p = sub.add_parser("demo", help="run an offline demonstration on synthetic imagery")
    add_detection_args(p)
    p.add_argument("--out", type=Path, default=Path("outputs/demo"), help="output directory")
    p.add_argument("--size", type=int, default=128, help="synthetic image width and height")

    p = sub.add_parser("benchmark", help="measure a live scan (default AOI: NEOM)")
    add_live_args(p, required=False)
    add_detection_args(p)
    p.add_argument("--out", type=Path, default=Path("outputs/benchmark"), help="output directory")
    p.add_argument("--offline", action="store_true", help="benchmark synthetic imagery only")
    p.add_argument("--size", type=int, default=256, help="offline synthetic image size")
    p.add_argument("--repeats", type=int, default=3, help="number of detection runs (default: 3)")
    p.add_argument("--json", action="store_true", help="print the full benchmark as JSON")
    return parser


def print_summary(summary: dict[str, Any]) -> None:
    print(f"Baseline:   {summary['before']['id']}")
    print(f"Comparison: {summary['after']['id']}")
    print(f"Anomalies:  {summary['anomaly_count']} ({summary['changed_area_ha']:.2f} ha)")
    for name, values in summary["by_class"].items():
        if values["count"]:
            print(f"  {name}: {values['count']} ({values['area_ha']:.2f} ha)")
    for kind, path in summary["outputs"].items():
        print(f"{kind}: {path}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = DetectorConfig(
            min_area_ha=args.min_area,
            sensitivity=args.sensitivity,
            contamination=args.contamination,
            random_state=args.seed,
        )
        if args.seed < 0 or args.seed > 2**32 - 1:
            raise ValueError("Seed must be between 0 and 4294967295")
        if args.command == "scan":
            print_summary(
                scan(
                    parse_bbox(args.bbox),
                    args.t0,
                    args.t1,
                    args.out,
                    max_cloud=args.max_cloud,
                    resolution=args.resolution,
                    config=cfg,
                    report=not args.no_report,
                )
            )
        elif args.command == "demo":
            print_summary(demo(args.out, size=args.size, seed=args.seed, config=cfg))
        elif args.command == "benchmark":
            record = run_benchmark(
                args.out,
                offline=args.offline,
                bbox=parse_bbox(args.bbox),
                t0=args.t0,
                t1=args.t1,
                resolution=args.resolution,
                max_cloud=args.max_cloud,
                repeats=args.repeats,
                size=args.size,
                config=cfg,
            )
            print(json.dumps(record, indent=2) if args.json else format_benchmark(record))
            if not args.json:
                print(f"\nSaved to {args.out / 'benchmark.json'}")
    except (OrbitSenseError, ValueError, OSError) as exc:
        print(f"orbitsense: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
