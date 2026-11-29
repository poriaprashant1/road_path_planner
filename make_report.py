"""Fill the IEEE template with the numbers in results/summary.json and compile."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results")
a = ap.parse_args()
res = Path(a.out)
d = json.load(open(res / "summary.json"))
S, P, M = d["summary"], d["paired"], d["meta"]
B, G, A, C = S["BFS"], S["Greedy"], S["A*"], S["A* clearance"]
camvid = M["format"] == "camvid"
if M["n_scenes"] < 200:
    print("WARNING: the project brief requires at least 200 scenes")


def row(name, s, full=True):
    n = name.replace("A*", "A*").replace("h=0", "$h=0$")
    if full:
        v = [f"{s['success_rate']:.1f}", f"{s['length']:.1f}", f"{s['nodes']:.0f}",
             f"{s['time_ms']:.2f}", f"{s['min_clear']:.2f}", f"{s['mean_clear']:.2f}", f"{s['turns']:.1f}"]
    else:
        v = [f"{s['length']:.1f}", f"{s['nodes']:.0f}", f"{s['time_ms']:.2f}",
             f"{s['min_clear']:.2f}", f"{s['turns']:.1f}"]
    return " & ".join([n] + v) + r"\\"


if camvid:
    data = (f"We use the {M['n_scenes']} pixel-annotated frames of CamVid~\\cite{{camvid}} in the "
            "11-class form distributed with the SegNet tutorial~\\cite{segnet}, at $480\\times360$ pixels. "
            "The road class is taken as drivable. CamVid was recorded in Cambridge, U.K., on largely "
            "structured streets. It is used here because it is real annotated road data that could be "
            "obtained for this study; IDD~\\cite{idd}, the intended target, was not accessible. The "
            "pipeline also reads IDD polygon and IDD Lite label files. All frames are used because "
            "nothing is trained. Frames come from video sequences, so they are not independent samples.")
    dataset, scope = "CamVid", " The evaluation uses CamVid, not Indian road data; validation on the India Driving Dataset remains to be done."
    limit = ("The results are from CamVid and say nothing yet about performance on Indian roads. "
             "The grid pipeline accepts IDD annotations, but this has been tested only on a small synthetic file.")
    future = "evaluation on IDD, "
else:
    release = "IDD Lite" if M["format"] == "idd-lite" else "the IDD segmentation release"
    cls = ("The level-1 drivable class is taken as drivable." if M["format"] == "idd-lite" else
           "The road, parking and drivable-fallback classes are taken as drivable.")
    data = (f"We use {M['n_scenes']} annotated scenes from {release} of the India Driving Dataset~\\cite{{idd}}. "
            f"{cls} Nothing is trained. Scenes drawn from the same drive sequence are not independent samples.")
    dataset, scope, future = "the India Driving Dataset", "", ""
    limit = f"The evaluation covers only the {M['n_scenes']} scenes used here, not every Indian road condition."

links = json.loads(Path("links.json").read_text())


def link(url):
    return r"\url{" + url + "}" if url else r"\textbf{[link to be added]}"


availability = ("\\section*{Code and Demonstration}\n"
                "Source code: " + link(links.get("repo")) + r"\\" + "\n"
                "Live demo: " + link(links.get("demo")))
if not all(links.get(k) for k in ("repo", "demo")):
    print("NOTE: fill in links.json, then rebuild the report")

values = {
    "LINKS": availability,
    "N": M["n_scenes"], "DATASET": dataset, "SCOPE_ABS": scope, "DATA_TEXT": data,
    "LIMIT_DATA": limit, "FUTURE": future, "SKIPPED": M["no_start_goal"],
    "REPEATS": M["repeats"], "PY": M["python"], "MACHINE": M["machine"].replace("_", r"\_"),
    "SR": f"{B['success_rate']:.1f}", "NSUCC": B["n_success"],
    "A_NODES": f"{A['nodes']:.0f}", "B_NODES": f"{B['nodes']:.0f}", "G_NODES": f"{G['nodes']:.0f}",
    "REDUCTION": f"{100 * (1 - A['nodes'] / B['nodes']):.1f}",
    "G_SUB": f"{P['greedy_suboptimal_pct']:.1f}", "G_MEAN": f"{P['greedy_extra_mean_pct']:.1f}",
    "G_MAX": f"{P['greedy_extra_max_pct']:.1f}", "GVA": "fewer" if G["nodes"] < A["nodes"] else "more",
    "FEWER": f"{P['astar_fewer_pct']:.1f}", "MED": f"{100 * P['node_ratio_median']:.1f}",
    "Q1": f"{100 * P['node_ratio_q1']:.1f}", "Q3": f"{100 * P['node_ratio_q3']:.1f}",
    "B_MS": f"{B['time_ms']:.2f}", "A_MS": f"{A['time_ms']:.2f}",
    "SPEED": f"{B['time_ms'] / A['time_ms']:.1f}",
    "Z_NODES": f"{S['A* h=0']['nodes']:.0f}", "E_NODES": f"{S['A* Euclidean']['nodes']:.0f}",
    "E_TURNS": f"{S['A* Euclidean']['turns']:.1f}", "A_TURNS": f"{A['turns']:.1f}",
    "F_NODES": f"{S['A* FIFO ties']['nodes']:.0f}",
    "A_CLR": f"{A['min_clear']:.2f}", "C_CLR": f"{C['min_clear']:.2f}",
    "A_MCLR": f"{A['mean_clear']:.2f}", "C_MCLR": f"{C['mean_clear']:.2f}",
    "A_LEN": f"{A['length']:.1f}", "C_LEN": f"{C['length']:.1f}", "C_NODES": f"{C['nodes']:.0f}",
    "A8_LEN": f"{S['8: A*']['length']:.2f}", "B8_LEN": f"{S['8: BFS']['length']:.2f}",
    "A8_NODES": f"{S['8: A*']['nodes']:.0f}", "B8_NODES": f"{S['8: BFS']['nodes']:.0f}",
    "MAIN_ROWS": "\n".join(row(k, S[k]) for k in ("BFS", "Greedy", "A*")),
    "ABL_ROWS": "\n".join(row(k, S[k], False) for k in
                          ("A*", "A* h=0", "A* Euclidean", "A* FIFO ties", "A* clearance",
                           "8: BFS", "8: Greedy", "8: A*")),
    "SENS_ROWS": "\n".join(
        f"{s['setting']} & {s['success_rate']:.1f} & {s['bfs_nodes']:.0f} & {s['astar_nodes']:.0f}\\\\"
        for s in d["sensitivity"]),
}
tex = Path("report/template.tex").read_text()
for k, v in values.items():
    tex = tex.replace(f"<<{k}>>", str(v))
assert "<<" not in tex, "unfilled placeholder"
(res / "report.tex").write_text(tex)
for _ in range(3):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
                   cwd=res, check=True, stdout=subprocess.DEVNULL)
shutil.copy(res / "report.pdf", "report/IEEE_Report_P31.pdf")
shutil.copy(res / "report.tex", "report/report.tex")
for f in res.glob("fig_*.pdf"):
    shutil.copy(f, "report")
print("report/IEEE_Report_P31.pdf")
