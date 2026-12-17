import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def time_text(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:.1f}h"
    if seconds >= 60:
        return f"{seconds / 60:.1f}m"
    return f"{seconds:.1f}s"


def perf_text(value: float, metric: str) -> str:
    return f"{value / 1000:.1f}k" if metric == "QPS" else f"{value:.1f}"


def result_cell(value: float | None, baseline: float, metric: str) -> str:
    if value is None:
        return "--"
    loss = (baseline - value) / baseline if metric == "QPS" else (value - baseline) / baseline
    text = perf_text(value, metric)
    return rf"\degraded{{{text}}} $\downarrow$" if loss >= 0.0005 else text


def table_tex(rows: list[dict]) -> str:
    groups: list[str] = []
    for row in rows:
        if row["group"] not in groups:
            groups.append(row["group"])
    body = []
    for group_index, group in enumerate(groups):
        selected = [row for row in rows if row["group"] == group]
        for index, row in enumerate(selected):
            baseline = row["grid_search_perf"]
            prefix = rf"\multirow{{{len(selected)}}}{{*}}{{{group}}}" if index == 0 else ""
            cells = [
                prefix,
                row["metric"],
                str(row["topK"]),
                f"{row['recall']:g}",
                perf_text(baseline, row["metric"]),
                time_text(row["grid_search_time"]),
                result_cell(row["gtune_no_pruning_perf"], baseline, row["metric"]),
                time_text(row["gtune_no_pruning_time"]),
                result_cell(row["gtune_pruning_perf"], baseline, row["metric"]),
                time_text(row["gtune_pruning_time"]),
                result_cell(row["bo_budget1_perf"], baseline, row["metric"]),
                time_text(row["bo_budget1_time"]),
                result_cell(row["bo_budget2_perf"], baseline, row["metric"]),
                time_text(row["bo_budget2_time"]),
            ]
            body.append(" & ".join(cells) + r" \\")
        if group_index + 1 < len(groups):
            body.append(r"\midrule")
    return (HERE / "table.tex").read_text().replace("@ROWS@", "\n".join(body))


if __name__ == "__main__":
    with (HERE / "table01.csv").open(newline="") as stream:
        data = list(csv.DictReader(stream))
    if [r["dataset"] for r in data] != ["sift10m"] * 7 + ["deep10m"] * 7:
        raise ValueError("Expected all 14 SIFT and DEEP scenarios")
    for row in data:
        row["group"] = {"sift10m": "SIFT-10M", "deep10m": "DEEP-10M"}[row["dataset"]]
        row["metric"] = "Latency (ms)" if row["metric"].lower().startswith("latency") else "QPS"
        for k in row:
            if k.endswith(("_perf", "_time")) or k == "recall":
                row[k] = float(row[k]) if row[k] else None
    (HERE / "generated.tex").write_text(table_tex(data))
