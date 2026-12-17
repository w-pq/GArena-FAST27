import csv
from collections import defaultdict
from pathlib import Path

from garena.formats import TargetSpec
from garena.scoring import SubsetObservation, rank_observations, retention_count

DATA = Path(__file__).resolve().parents[1] / "data"
DATASETS = ("sift10m", "deep10m")
SCENARIOS = (
    (100, 0.9, "QPS"),
    (10, 0.9, "QPS"),
    (1000, 0.9, "QPS"),
    (100, 0.85, "QPS"),
    (100, 0.95, "QPS"),
    (100, 0.99, "QPS"),
    (100, 0.9, "LATENCY"),
)
VALUES = sorted(set(range(4, 65, 4)) - {44})
GRID = [(m, e) for m in VALUES for e in VALUES]
FRACTIONS = (1, 2, 5, 10, 20)
RECALLS = (0.85, 0.9, 0.95)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Empty output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def config(row):
    return int(row["M"]), int(row["efConstruction"])


def target(row):
    return int(row["topK"]), float(row["recall_threshold"]), row["metric"]


def performance(row):
    return float(row["performance"]) if row["target_achieved"] == "1" else -1.0


def optimum(values, scenario):
    return (min if scenario[2] == "LATENCY" else max)(v for v in values if v > 0)


def checked_insert(group, row):
    key = config(row)
    if key in group or key not in GRID:
        raise ValueError(f"Unexpected or duplicate configuration {key}")
    group[key] = row


class Inputs:
    def __init__(self, folder=DATA):
        self.full = defaultdict(dict)
        self.main = defaultdict(dict)
        self.fractions = defaultdict(dict)
        self.orders = defaultdict(list)
        self.ratios = read(folder / "component_ratios.csv")
        for r in read(folder / "query_metrics.csv"):
            checked_insert(self.full[r["dataset"], target(r)], r)
        for r in read(folder / "subset_metrics.csv"):
            ds, pct = r["dataset"], int(r["fraction_pct"])
            if ds not in DATASETS or pct not in FRACTIONS:
                raise ValueError(f"Unknown subset for {ds} at {pct}%")
            if pct == 5:
                if target(r) not in SCENARIOS or r["status"] != "measured":
                    raise ValueError(f"Invalid subset for {ds} at {pct}%")
                checked_insert(self.main[ds, target(r)], r)
            elif target(r) != SCENARIOS[0]:
                raise ValueError(f"Unexpected subset target for {ds} at {pct}%")
            else:
                checked_insert(self.fractions[ds, pct], r)
            if r["status"] == "measured" and not (r["curve_ef"] and r["curve_recall"]):
                raise ValueError(f"Incomplete subset curve for {ds} at {pct}%")
        for r in read(folder / "search_orders.csv"):
            order = self.orders[r["dataset"], float(r["recall"]) if r["recall"] else None]
            if int(r["position"]) != len(order) + 1 or config(r) in order:
                raise ValueError(f"Invalid order at {r}")
            order.append(config(r))
        for ds in DATASETS:
            if set(self.orders[ds, None]) != set(GRID):
                raise ValueError(f"Incomplete {ds} BO sequence")
            for t in SCENARIOS:
                for group in (self.full, self.main):
                    if len(group[ds, t]) != 225:
                        raise ValueError(f"Incomplete {ds} query grid for {t}")
            for pct in FRACTIONS:
                if pct == 5:
                    self.fractions[ds, pct] = self.main[ds, SCENARIOS[0]]
                    continue
                group = self.fractions[ds, pct]
                missing = {k for k, r in group.items() if r["status"] != "measured"}
                if any(
                    group[k]["status"] != "not_collected"
                    or group[k]["performance"]
                    or group[k]["target_achieved"]
                    for k in missing
                ):
                    raise ValueError("Uncollected observations must be marked and left blank")
                if len(group) != 225 or missing != ({(4, 4)} if ds == "deep10m" else set()):
                    raise ValueError(f"Unexpected subset grid for {ds} at {pct}%")
            for recall in RECALLS:
                if len(self.orders[ds, recall]) != 20 or set(self.orders[ds, recall]) != set(
                    self.orders[ds, RECALLS[0]]
                ):
                    raise ValueError(f"Incomplete batch-size order for {ds}, {recall}")

    def scores(self, ds, t, *, pct=5, alpha=0.5):
        if pct != 5 and t != SCENARIOS[0]:
            raise ValueError(f"No subset curves for {t} at {pct}%")
        group = self.main[ds, t] if pct == 5 else self.fractions[ds, pct]
        points = []
        for m, e in self.orders[ds, None]:
            row = group[m, e]
            if row["status"] == "not_collected":
                continue
            curve = list(zip(
                map(int, row["curve_ef"].split(";")),
                map(float, row["curve_recall"].split(";")),
                strict=True,
            ))
            points.append(SubsetObservation(
                config=dict(M=m, efConstruction=e), performance=performance(row),
                actual_recall=float(row["recall"]), anchor_search_param=int(row["ef"]),
                curve=curve,
            ))
        target_spec = TargetSpec(t[2].lower(), t[0], 1000, t[1])
        return rank_observations(points, target_spec, alpha)

    def select(self, ds, t, *, pct=5, alpha=0.5, keep=0.5):
        scores = self.scores(ds, t, pct=pct, alpha=alpha)
        return [config(x.config) for x in scores[:retention_count(len(scores), keep)]]

    def retained(self, ds, t, method="SP+PP"):
        alpha = {"SP": 1, "PP": 0, "SP+PP": 0.5}[method]
        return self.select(ds, t, alpha=alpha)

    def batches(self, ds, t, pruned):
        order = self.orders[ds, None]
        if pruned:
            keep = set(self.retained(ds, t))
            order = [k for k in order if k in keep]
        groups = [order[i : i + 10] for i in range(0, len(order), 10)]
        if pruned:
            for group in groups:
                group.sort(key=lambda k: (k[0], int(self.main[ds, t][k]["m_tie_order"])))
        return groups
