import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
AE = HERE.parents[1]
PLOTS = {
    "table01": ("generated.pdf", "table01.csv"),
    "fig10": (
        "performance_buildtime.pdf",
        "performance_buildtime.csv",
        "sift1b_0.01_hnsw_baseline_topk100_recall0.9_225.csv",
        "sift1b_0.01_hnsw_baseline_topk100_recall0.95_225.csv",
    ),
    "fig11": ("ablation.pdf", "total_build_times.csv", "breakdown_data.csv"),
    "fig12": ("tech1_comparison.pdf", "cache-modes.csv"),
    "fig13": ("contention_free.pdf", "contention_free.csv"),
    "table03": ("table03.pdf", "table03.csv"),
    "fig14": ("tuning_time_by_recall_t.pdf", "build_time.csv"),
    "fig15": (
        "sensitivity.pdf",
        "sensitivity_quality.csv",
        "sensitivity_runtime.csv",
        "deep_sensitivity_quality.csv",
        "deep_sensitivity_runtime.csv",
    ),
}


def render(asset, source, destination, log=None):
    filename, *inputs = PLOTS[asset]
    program = AE / "experiments" / asset
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONPATH": str(HERE)}
    env.pop("ABLATION_PREVIEW_PNG", None)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="garena-plot-") as temp:
        stage = Path(temp) / "plots" / asset
        stage.mkdir(parents=True)
        (Path(temp) / "exp-figs").mkdir()
        for name in inputs:
            shutil.copyfile(source / name, stage / name)
        shutil.copyfile(program / "plot.py", stage / "plot.py")
        if asset == "table01":
            shutil.copyfile(program / "table.tex", stage / "table.tex")
        options = dict(cwd=stage, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        subprocess.run([sys.executable, "-B", "plot.py"], **options)
        if asset == "table01":
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "tex_to_png.py"),
                    "generated.tex",
                    "--pdf",
                    filename,
                    "--png",
                    "generated.png",
                    "--dpi",
                    "898",
                    "--trim-png",
                    "--png-density",
                    "113.38",
                    "--png-size",
                    "6440x1998",
                ],
                **options,
            )
            shutil.copyfile(stage / "generated.png", destination / "table01.png")
        with pymupdf.open(stage / filename) as doc:
            if len(doc) != 1:
                raise ValueError(f"{asset} must produce one page")
            if asset != "table01":
                doc[0].get_pixmap(dpi=432).save(destination / f"{asset}.png")
        shutil.copyfile(stage / filename, destination / f"{asset}.pdf")


def main():
    cli = argparse.ArgumentParser(
        description="Render normalized CSVs in isolation, never falling back to paper timings."
    )
    cli.add_argument("asset", choices=["all", *PLOTS])
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--output-dir", type=Path, required=True)
    args = cli.parse_args()
    for key in PLOTS if args.asset == "all" else [args.asset]:
        src = args.run_dir / "experiments" / key
        if json.loads((src / "manifest.json").read_text())["status"] != "complete":
            cli.error(f"Incomplete {key}")
        render(key, src / "data", args.output_dir)


if __name__ == "__main__":
    main()
