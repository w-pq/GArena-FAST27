import math

from AE.shared.runner.inputs import GRID, RECALLS, write


def breakdown(totals, ratios):
    rows = []
    for r in ratios:
        name = r["strategy"]
        total = totals[name + "_time"]
        pre = totals["pre_screening_s"] if name.endswith("_pruning") else 0.0
        basis = total - pre if r["basis"] == "after_prescreening" else total
        parts = {
            field: basis * float(r[field])
            for field in ("distance_calculation", "write_distance_cache", "read_distance_cache")
        }
        parts["other"] = total - pre - sum(parts.values())
        if not all(math.isfinite(x) and x >= 0 for x in parts.values()):
            raise ValueError(f"Invalid fractional estimate for {name}")
        rows.append(dict(strategy=name, total_time=total, **parts, pre_screening=pre))
    if {r["strategy"] for r in rows} != {"gridsearch", "grid_pruning", "cache", "cache_pruning"}:
        raise ValueError("Missing ablation ratio")
    return rows


def collect(run):
    ds = "sift10m"
    serial = run.serial(ds, GRID, run.table01_threads)
    rows = []
    for recall in RECALLS:
        t = 100, recall, "QPS"
        pre = sum(float(r["test_s"]) for r in run.inputs.main[ds, t].values())

        def sweep(pruned):
            if run.search_times is not None:
                return run.search_times[ds, t][pruned]
            return sum(
                run.batch(ds, g, run.table01_threads) for g in run.inputs.batches(ds, t, pruned)
            )

        row = dict(
            recall_threshold=recall,
            gridsearch_time=sum(serial.values()),
            grid_pruning_time=sum(serial[k] for k in run.inputs.retained(ds, t)) + pre,
            cache_time=sweep(False),
            cache_pruning_time=sweep(True),
            pre_screening_s=pre,
        )
        rows.append(row)
        if recall == 0.9:
            write(run.data / "breakdown_data.csv", breakdown(row, run.inputs.ratios))
    write(run.data / "total_build_times.csv", rows)
