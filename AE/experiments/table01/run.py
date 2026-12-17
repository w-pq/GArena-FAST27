from AE.shared.runner.inputs import (
    DATASETS,
    GRID,
    SCENARIOS,
    optimum,
    performance,
    write,
)


def progress(run, ds, t, *, pruned=False, serial=None, stop=False):
    groups = run.inputs.batches(ds, t, pruned)
    full = run.inputs.full[ds, t]
    goal = optimum((performance(full[k]) for g in groups for k in g), t)
    elapsed = 0.0
    best = 0.0
    points = []
    for group in groups:
        elapsed += (
            sum(serial[k] for k in group)
            if serial is not None
            else run.batch(ds, group, run.table01_threads)
        )
        valid = [v for v in [best, *(performance(full[k]) for k in group)] if v > 0]
        best = optimum(valid, t) if valid else 0.0
        points.append((elapsed, best))
        if stop and best == goal:
            break
    return points


def collect(run):
    rows = []
    for ds in DATASETS:
        serial = run.serial(ds, GRID, run.table01_threads)
        for t in SCENARIOS:
            bo = progress(run, ds, t, serial=serial)
            plain = progress(run, ds, t, stop=True)[-1]
            pruned = progress(run, ds, t, pruned=True, stop=True)[-1]

            def budget(limit):
                return limit, ([value for elapsed, value in bo if elapsed <= limit] or [bo[0][1]])[
                    -1
                ]

            row = dict(
                dataset=ds, topK=t[0], recall=t[1], metric="Latency" if t[2] == "LATENCY" else "QPS"
            )
            for label, (seconds, value) in [
                ("grid_search", bo[-1]),
                ("gtune_no_pruning", plain),
                ("gtune_pruning", pruned),
                ("bo_budget1", budget(plain[0])),
                ("bo_budget2", budget(pruned[0])),
            ]:
                row[label + "_perf"] = value
                row[label + "_time"] = seconds
            rows.append(row)
    write(run.data / "table01.csv", rows)
