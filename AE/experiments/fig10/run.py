from AE.experiments.table01.run import progress
from AE.shared.runner.inputs import GRID, performance, write


def parallel_curve(run, ds, t, pruned):
    points = progress(run, ds, t, pruned=pruned, stop=run.search_times is not None)
    if run.search_times is not None:
        total = run.search_times[ds, t][pruned]
        elapsed, best = points[-1]
        if elapsed > total:
            raise ValueError(
                f"First optimum at {elapsed}s exceeds the {total}s full search for {t}, "
                f"pruned={pruned}. Use --measure-missing-batches."
            )
        if elapsed < total:
            points.append((total, best))
    return points


def collect(run):
    ds = "sift10m"
    serial = run.serial(ds, GRID, run.table01_threads)
    rows = []
    for recall in (0.9, 0.95):
        t = (100, recall, "QPS")
        full = run.inputs.full[ds, t]
        baseline = [
            dict(
                M=m,
                efConstruction=e,
                build_time=serial[m, e],
                performance_value=performance(full[m, e]),
            )
            for m, e in GRID
        ]
        write(run.data / f"sift1b_0.01_hnsw_baseline_topk100_recall{recall}_225.csv", baseline)
        for label, points in [
            ("Bayesian Optimization", progress(run, ds, t, serial=serial)),
            ("GArena w/o Pruning", parallel_curve(run, ds, t, False)),
            ("GArena w/ Pruning", parallel_curve(run, ds, t, True)),
        ]:
            for seconds, best in [(0.0, 0.0)] + points:
                rows.append(
                    dict(
                        dataset=ds,
                        query_threads=384,
                        topK=100,
                        recall_threshold=recall,
                        metric_type="QPS",
                        strategy=label,
                        cumulative_time=seconds,
                        best_performance=best,
                    )
                )
    write(run.data / "performance_buildtime.csv", rows)
