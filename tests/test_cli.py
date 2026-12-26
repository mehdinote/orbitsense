import json

import pytest

from orbitsense import cli
from orbitsense.detector import detect
from orbitsense.stac import OrbitSenseError, ScenePair
from orbitsense.visualize import write_report


def test_demo(tmp_path, capsys):
    out = tmp_path / "demo"
    assert cli.main(["demo", "--out", str(out)]) == 0
    data = json.loads((out / "anomalies.geojson").read_text())
    assert len(data["features"]) == 5
    html = (out / "report.html").read_text()
    assert "Esri World Imagery" in html
    assert "server.arcgisonline.com" in html
    assert "Synthetic demonstration" in html
    assert "<script src=" not in html
    assert "<link " not in html
    assert "@@" not in html.split("<script>")[0]
    assert (out / "summary.json").exists()
    assert "Anomalies:  5" in capsys.readouterr().out


def test_scan(tmp_path, pair, monkeypatch):
    calls = {}

    def fake_load(bbox, t0, t1, **kwargs):
        calls.update(bbox=bbox, t0=t0, t1=t1, **kwargs)
        return ScenePair(*pair, {"stac_search_s": 0.1, "cog_read_s": 0.2})

    import orbitsense.pipeline as pipeline

    monkeypatch.setattr(pipeline, "load_pair", fake_load)
    out = tmp_path / "scan"
    code = cli.main(
        [
            "scan",
            "--bbox",
            "35.25,27.89,35.33,27.96",
            "--t0",
            "2024-07-01",
            "--t1",
            "2025-07-01",
            "--out",
            str(out),
            "--no-report",
            "--min-area",
            "26",
        ]
    )
    assert code == 0
    assert calls["bbox"] == (35.25, 27.89, 35.33, 27.96)
    assert not (out / "report.html").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["config"]["min_area_ha"] == 26
    assert "total_s" in summary["timings"]


def test_cli_error(tmp_path, capsys, monkeypatch):
    def fail(*args, **kwargs):
        raise OrbitSenseError("service unavailable")

    monkeypatch.setattr(cli, "scan", fail)
    assert (
        cli.main(
            [
                "scan",
                "--bbox",
                "35.25",
                "27.89",
                "35.33",
                "27.96",
                "--t0",
                "2024-07-01",
                "--t1",
                "2025-07-01",
                "--out",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert "service unavailable" in capsys.readouterr().err


def test_offline_benchmark(tmp_path, capsys):
    assert (
        cli.main(
            [
                "benchmark",
                "--offline",
                "--size",
                "64",
                "--repeats",
                "1",
                "--out",
                str(tmp_path),
                "--json",
            ]
        )
        == 0
    )
    record = json.loads(capsys.readouterr().out)
    assert record["mode"] == "synthetic"
    assert record["total_pixels"] == 4096
    assert record["throughput"]["valid_pixels_per_s"] > 0
    assert json.loads((tmp_path / "benchmark.json").read_text()) == record


def test_report_escapes_content(tmp_path, pair):
    data = detect(*pair).geojson
    data["properties"]["before"]["id"] = "</script><script>alert(1)</script>"
    path = write_report(data, tmp_path / "report.html", title="<b>Test</b>")
    html = path.read_text()
    assert "</script><script>alert(1)</script>" not in html
    assert "<title>&lt;b&gt;Test&lt;/b&gt;</title>" in html


def test_bbox_parser():
    assert cli.parse_bbox(["1,2,3,4"]) == cli.parse_bbox(["1", "2", "3", "4"])
    with pytest.raises(ValueError):
        cli.parse_bbox(["1,2"])
