from AE.shared.runner.inputs import SCENARIOS, optimum, performance, write


def collect(run):
    rows = []
    for t in SCENARIOS:
        full = run.inputs.full["sift10m", t]
        row = dict(metric="Latency" if t[2] == "LATENCY" else "QPS", topK=t[0], recall=t[1])
        for method in ("SP", "PP", "SP+PP"):
            kept = run.inputs.retained("sift10m", t, method)
            row[method] = optimum((performance(full[k]) for k in kept), t)
        rows.append(row)
    write(run.data / "table03.csv", rows)
