# P31: Heuristic Path Planner for Unstructured Road Scenes (SIH26037)

Drivable-area mask -> occupancy grid -> BFS, Greedy Best-First and A*.

## Setup
    pip install -r requirements.txt
    python -m pytest -q

## Data
Put one of these in `data/` (not included in the zip):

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
