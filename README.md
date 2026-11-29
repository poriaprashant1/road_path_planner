# P31: Heuristic Path Planner for Unstructured Road Scenes (SIH26037)

Drivable-area mask -> occupancy grid -> BFS, Greedy Best-First and A*.

## Live demo
Link: _add after deployment_

Run locally:

    pip install -r requirements.txt
    streamlit run app.py

Deploy: on https://share.streamlit.io choose "Create app", pick this repository,
branch `main`, main file `app.py`.

## Setup
    pip install -r requirements.txt
    python -m pytest -q

## Data
Put one of these in `data/` (full datasets are not in this repository; `sample_data/` has ten CamVid frames for the demo, see its ATTRIBUTION.md):

| --format   | Dataset | Files read |
|------------|---------|------------|
| `idd-lite` | IDD Lite (register at https://idd.insaan.iiit.ac.in) | `*_label.png` |
| `idd`      | IDD Segmentation (same site) | `*_polygons.json` |
| `camvid`   | CamVid, `CamVid/` folder of github.com/alexgkendall/SegNet-Tutorial | `*annot/*.png` |

The current report uses CamVid (701 scenes). The two IDD loaders have not yet
been run on real IDD files (the polygon loader has a synthetic test only).

## Run (example: IDD Lite)
    python evaluate.py    --data data/idd-lite --format idd-lite --out results_idd
    python figures.py     --data data/idd-lite --format idd-lite --out results_idd
    python make_report.py --out results_idd

`make_report.py` needs `pdflatex` with IEEEtran, or upload `report/` to Overleaf.

## Outputs
- `results/per_scene.csv`: success, path length, clearance, nodes, time for every scene
- `results/summary.json`: means, paired statistics, sensitivity
- `report/IEEE_Report_P31.pdf`

Put the repository and demo URLs in `links.json` and rerun `make_report.py`.
