from AE.experiments.fig15.placement import window_placement
from AE.shared.runner.inputs import FRACTIONS, SCENARIOS, performance, write

SCENARIO = SCENARIOS[0]
ALPHAS = (0, 0.25, 0.5, 0.75, 1)
WINDOW_GRID = [(m, e) for m in (24, 28, 32, 36) for e in (24, 28, 32, 36, 40)]


def quality(inputs, ds):
    full = {k: performance(r) for k, r in inputs.full[ds, SCENARIO].items()}
    best = max(full.values())

    def point(parameter, value, **options):
        selected = inputs.select(ds, SCENARIO, **options)
        return dict(
            parameter=parameter,
            value=value,
            selected_performance=max(full[k] for k in selected),
            optimal_performance=best,
        )

    for pct in FRACTIONS:
        yield point("subset_fraction", f"{pct}pct", pct=pct)
    for keep in (0.25, 0.5, 0.75, 1):
        yield point("retention_ratio", keep, keep=keep)
    for alpha in ALPHAS:
        yield point("alpha", alpha, alpha=alpha)


def collect(run):
    run.command_prefix = window_placement(128)
    for ds in ("deep10m", "sift10m"):
        prefix = "deep_" if ds == "deep10m" else ""
        write(run.data / f"{prefix}sensitivity_quality.csv", quality(run.inputs, ds))
        rows = []
        for window in (25, 50, 100, 200, 400):
            total = run.sweep(ds, WINDOW_GRID, 10, window)
            rows.append(dict(parameter="W", value=window, repeat=1, tuning_time_s=total))
        write(run.data / f"{prefix}sensitivity_runtime.csv", rows)
