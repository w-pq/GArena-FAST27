import json

from AE.shared.runner.inputs import DATASETS, RECALLS, write
from AE.shared.runner.measure import duration


def load_sweeps(path):
    times = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["dataset"], tuple(map(tuple, row["configs"])), row["batch_size"]
        if row["threads"] != 128 or row["window"] != 100 or key in times:
            raise ValueError("Inconsistent Figure 14 sweep")
        times[key] = duration(row["tuning_time_s"])
    return times


def collect(run, *, sweeps=None):
    if sweeps is not None:
        times = load_sweeps(sweeps)
    rows = []
    for ds in DATASETS:
        grid = sorted(run.inputs.orders[ds, RECALLS[0]])
        serial_s = sum(run.serial(ds, grid, 128).values())
        for recall in RECALLS:
            order = run.inputs.orders[ds, recall]
            if sorted(order) != grid:
                raise ValueError(f"Inconsistent Figure 14 grid for {ds}")
            for size in (1, 2, 5, 10):
                if size == 1:
                    seconds = serial_s
                elif sweeps is None:
                    seconds = run.sweep(ds, order, size)
                else:
                    key = ds, tuple(order), size
                    if key not in times:
                        raise ValueError(f"Missing Figure 14 sweep for {ds}, R={recall}, T={size}")
                    seconds = times.pop(key)
                rows.append(
                    dict(T=size, dataset=ds, target=f"qps_100_1000_{recall}", build_time_s=seconds)
                )
    if sweeps is not None:
        if times:
            raise ValueError("Unexpected Figure 14 sweeps")
        (run.raw / "sweeps.jsonl").write_bytes(sweeps.read_bytes())
    write(run.data / "build_time.csv", rows)
