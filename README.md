# OrbitSense

**Satellite imagery change and anomaly detection on public Sentinel-2 data.**

Finding new construction, land clearing, flooding, and burn scars usually means downloading huge satellite scenes or paying for a monitoring platform. OrbitSense takes a bounding box and two date ranges, streams only the pixels it needs, and returns ranked change polygons plus an interactive map. No API keys and no labeled training data are required.

![OrbitSense detections around NEOM, Saudi Arabia](docs/neom-report.jpg)

## Architecture

```mermaid
flowchart LR
    A[Bounding box and two date ranges] --> B[Element 84 Earth Search STAC]
    B --> C[Windowed Sentinel-2 L2A COG reads]
    C --> D[Common UTM grid and reflectance calibration]
    D --> E[SCL cloud and defect masking]
    E --> F[NDVI, NDBI, NDWI, NBR and change vectors]
    F --> G[Spectral thresholds + Isolation Forest]
    G --> H[Morphology, connected components and area filter]
    H --> I[WGS84 GeoJSON]
    H --> J[Interactive Leaflet report]
```

## Quickstart

Requires Python 3.10 or newer.

```bash
git clone https://github.com/mehdinote/orbitsense.git
cd orbitsense
python -m venv .venv
source .venv/bin/activate
pip install -e .
orbitsense demo --out outputs/demo
```

Open `outputs/demo/report.html` in a browser. The demo runs offline on synthetic imagery with five known types of change. Leaflet is embedded in every report; only the Esri satellite basemap requires an internet connection.

## CLI

```bash
# Compare two periods over NEOM, Saudi Arabia
orbitsense scan \
  --bbox 35.25,27.89,35.33,27.96 \
  --t0 2020-08-01/2020-08-31 \
  --t1 2025-08-01/2025-08-31 \
  --out outputs/neom

# Permian Basin at 10 m, keeping clusters of at least 1 hectare
orbitsense scan \
  --bbox=-102.10,31.85,-102.04,31.90 \
  --t0 2020-08-01/2020-08-31 \
  --t1 2025-08-01/2025-08-31 \
  --resolution 10 --min-area 1 --max-cloud 10 \
  --out outputs/permian

# Casablanca urban edge, GeoJSON only
orbitsense scan \
  --bbox=-7.72,33.52,-7.65,33.58 \
  --t0 2020-08-01/2020-08-31 \
  --t1 2025-08-01/2025-08-31 \
  --out outputs/casablanca --no-report

# Live benchmark (NEOM by default) and offline benchmark
orbitsense benchmark --out outputs/benchmark
orbitsense benchmark --offline --size 512 --repeats 3
```

| Option | Default | Description |
| --- | --- | --- |
| `--bbox` | required for `scan` | WGS84 `west,south,east,north`. Use `--bbox=-102,...` for negative western coordinates. |
| `--t0`, `--t1` | required for `scan` | A single UTC day or an inclusive `start/end` range. |
| `--max-cloud` | `20` | Maximum scene-level cloud cover, in percent. |
| `--resolution` | `20` | Analysis grid size in meters; minimum 10. |
| `--min-area` | `0.5` | Minimum retained cluster area in hectares. |
| `--sensitivity` | `1.0` | Detection sensitivity from 0.25 to 4; higher values flag smaller changes. |
| `--contamination` | `0.1` | Expected outlier fraction used by Isolation Forest. |

Each run writes `anomalies.geojson`, `report.html`, and `summary.json` to the output directory. Live scans fail with an error if no suitable imagery is available; they never silently switch to synthetic data.

## How detection works

1. **Ingestion.** Search the public `sentinel-2-l2a` collection and rank scenes by coverage and cloud cover. Read B02, B03, B04, B08, B11, B12, and SCL through HTTP range requests, then align all bands to one metric UTM grid. Reflectance calibration respects offsets already applied by Earth Search.
2. **Masking.** Exclude pixels that are no-data, saturated or defective, cloud shadow, cloud, cirrus, or snow in either scene (SCL 0, 1, 3, 8, 9, 10, 11).
3. **Scoring.** Compute changes in NDVI, NDBI, NDWI, and NBR, plus the Euclidean magnitude of the six-band reflectance change vector. Fit an Isolation Forest on a deterministic sample of valid pixels and combine its scores with minimum spectral-change thresholds.
4. **Clustering.** Remove isolated noise with morphological opening and closing, label connected components, and discard clusters below the minimum area.
5. **Classification.** Assign each cluster a heuristic class: `construction_or_clearing`, `vegetation_loss`, `water_change`, `thermal_or_burn_disturbance`, or `surface_anomaly`. Severity ranges from 0 to 100.

## Benchmark

Live run on December 26, 2026 over the NEOM coast and airport area, Saudi Arabia (`35.25,27.89,35.33,27.96`), comparing **August 25, 2020** (`S2B_36RYR_20200825_1_L2A`) with **August 29, 2025** (`S2B_36RYR_20250829_0_L2A`). The 20 m grid contained 159,192 pixels, of which 152,601 were valid in both scenes.

| Metric | Result |
| --- | ---: |
| STAC search (both periods) | 1.416 s |
| Windowed COG reads and alignment | 1.644 s |
| Cloud masking and spectral indices | 0.013 s |
| Isolation Forest and classification | 1.189 s |
| Spectral + inference total | 1.202 s |
| Morphology and polygon export | 0.066 s |
| GeoJSON and HTML report writing | 0.676 s |
| Total pipeline | 5.004 s |
| Spectral + inference throughput | 126,980 valid pixels/s |
| Anomalies detected | 59 |
| Changed area | 218.56 ha |

Of the 59 detections, 54 were classified as construction or clearing (212.68 ha). Network stages were measured once; detection stages are medians of three runs. Throughput divides valid pixels by the combined spectral and inference time. The machine was a Linux VM with 8 Intel Xeon CPUs running Python 3.13.5. Full measurements are in [`benchmarks/results/neom-2020-2025.json`](benchmarks/results/neom-2020-2025.json).

```bash
python benchmarks/run_benchmark.py --out outputs/benchmark
```

## Output schema

`anomalies.geojson` is an RFC 7946 `FeatureCollection`. Coordinates are WGS84 longitude and latitude. The collection also includes a `bbox` and a `properties` object with scene metadata, valid-pixel counts, and totals by class.

```json
{
  "type": "FeatureCollection",
  "bbox": [
    35.25,
    27.89,
    35.33,
    27.96
  ],
  "features": [
    {
      "type": "Feature",
      "id": 50,
      "bbox": [
        35.2897829,
        27.9171877,
        35.2920322,
        27.9195228
      ],
      "geometry": {
        "type": "Polygon",
        "coordinates": [
          [
            [
              35.2916298,
              27.9195228
            ],
            [
              35.291626,
              27.9193424
            ],
            [
              35.2912198,
              27.9193491
            ],
            [
              35.291216,
              27.9191687
            ],
            [
              35.2910129,
              27.9191721
            ],
            [
              35.2910053,
              27.9188113
            ],
            [
              35.2905991,
              27.9188181
            ],
            [
              35.2906029,
              27.9189985
            ],
            [
              35.2903998,
              27.9190018
            ],
            [
              35.2904036,
              27.9191822
            ],
            [
              35.2899974,
              27.919189
            ],
            [
              35.2899936,
              27.9190086
            ],
            [
              35.2897905,
              27.919012
            ],
            [
              35.2897829,
              27.9186512
            ],
            [
              35.289986,
              27.9186478
            ],
            [
              35.2899708,
              27.9179262
            ],
            [
              35.2901738,
              27.9179228
            ],
            [
              35.2901624,
              27.9173816
            ],
            [
              35.2903655,
              27.9173782
            ],
            [
              35.2903617,
              27.9171978
            ],
            [
              35.290971,
              27.9171877
            ],
            [
              35.2909748,
              27.9173681
            ],
            [
              35.2911779,
              27.9173647
            ],
            [
              35.2911817,
              27.9175451
            ],
            [
              35.2913848,
              27.9175417
            ],
            [
              35.2913886,
              27.9177221
            ],
            [
              35.2911855,
              27.9177255
            ],
            [
              35.2911893,
              27.9179059
            ],
            [
              35.2909862,
              27.9179093
            ],
            [
              35.2909938,
              27.9182701
            ],
            [
              35.2907907,
              27.9182735
            ],
            [
              35.2907983,
              27.9186343
            ],
            [
              35.2912045,
              27.9186275
            ],
            [
              35.2912007,
              27.9184471
            ],
            [
              35.2914038,
              27.9184437
            ],
            [
              35.2914076,
              27.9186241
            ],
            [
              35.2918138,
              27.9186174
            ],
            [
              35.2918176,
              27.9187978
            ],
            [
              35.2920207,
              27.9187944
            ],
            [
              35.2920322,
              27.9193356
            ],
            [
              35.2918291,
              27.919339
            ],
            [
              35.2918329,
              27.9195194
            ],
            [
              35.2916298,
              27.9195228
            ]
          ],
          [
            [
              35.2899898,
              27.9188282
            ],
            [
              35.2901929,
              27.9188248
            ],
            [
              35.2901891,
              27.9186444
            ],
            [
              35.289986,
              27.9186478
            ],
            [
              35.2899898,
              27.9188282
            ]
          ],
          [
            [
              35.2901777,
              27.9181032
            ],
            [
              35.2903807,
              27.9180998
            ],
            [
              35.2903769,
              27.9179194
            ],
            [
              35.2901738,
              27.9179228
            ],
            [
              35.2901777,
              27.9181032
            ]
          ],
          [
            [
              35.29058,
              27.917916
            ],
            [
              35.2907831,
              27.9179127
            ],
            [
              35.2907793,
              27.9177323
            ],
            [
              35.2905762,
              27.9177356
            ],
            [
              35.29058,
              27.917916
            ]
          ],
          [
            [
              35.2905724,
              27.9175552
            ],
            [
              35.2907755,
              27.9175518
            ],
            [
              35.2907717,
              27.9173714
            ],
            [
              35.2905686,
              27.9173748
            ],
            [
              35.2905724,
              27.9175552
            ]
          ]
        ]
      },
      "properties": {
        "id": 50,
        "change_type": "construction_or_clearing",
        "area_ha": 2.6,
        "pixel_count": 65,
        "severity": 75.86,
        "anomaly_score": 0.6335,
        "delta_ndvi": 0.0173,
        "delta_ndbi": 0.0376,
        "delta_ndwi": -0.0281,
        "delta_nbr": -0.1036,
        "cva": 0.4752
      }
    }
  ],
  "properties": {
    "anomaly_count": 59,
    "changed_area_ha": 218.56
  }
}
```

The collection above shows one feature and abbreviated metadata. All deltas are comparison minus baseline.

## Python API

```python
from orbitsense.detector import DetectorConfig, detect
from orbitsense.stac import load_pair

pair = load_pair(
    (35.25, 27.89, 35.33, 27.96),
    t0="2020-08-01/2020-08-31",
    t1="2025-08-01/2025-08-31",
)
result = detect(pair.before, pair.after, DetectorConfig(min_area_ha=1.0))
print(result.geojson["properties"]["anomaly_count"])
```

## Limitations

- Classes are spectral heuristics, not confirmed land-use labels. Sentinel-2 has no thermal band; burn disturbance is inferred from near-infrared and shortwave-infrared changes.
- Compare the same season where possible. Agricultural cycles, illumination, and residual undetected clouds can still produce changes.
- Each period uses a single scene. The default grid limit is 4 million pixels; split larger regions into multiple scans.
- Bounding boxes that cross the antimeridian and areas outside UTM latitudes are not supported.

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
```

The test suite blocks network access and uses deterministic synthetic scenes and local GeoTIFFs.

## License and data

OrbitSense is released under the [MIT License](LICENSE). Contains modified Copernicus Sentinel data. Imagery is accessed through [Element 84 Earth Search](https://earth-search.aws.element84.com/v1). Map reports bundle [Leaflet](https://leafletjs.com/) under its BSD 2-Clause license; satellite basemap tiles are provided by Esri.
