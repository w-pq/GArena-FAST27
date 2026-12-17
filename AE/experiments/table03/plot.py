import csv
from pathlib import Path

import pymupdf as pdf

DATA = OUT = Path(__file__).resolve().parent

REGULAR, BOLD, ITALIC = "tiro", "tibo", "tiit"
BLACK, RED = (0, 0, 0), (0.60, 0.12, 0.12)
SCENARIOS = [
    ("QPS", 100, 0.9),
    ("QPS", 10, 0.9),
    ("QPS", 1000, 0.9),
    ("QPS", 100, 0.85),
    ("QPS", 100, 0.95),
    ("QPS", 100, 0.99),
    ("Latency", 100, 0.9),
]


def read_rows(name):
    with (DATA / (name + ".csv")).open(newline="") as f:
        result = {}
        for r in csv.DictReader(f):
            key = (r["metric"], int(r["topK"]), float(r["recall"]))
            if key not in SCENARIOS or key in result or r.get("dataset", "sift10m") != "sift10m":
                raise ValueError(f"{name} has an unexpected scenario {key}")
            result[key] = r
    return [result[k] for k in SCENARIOS]


class Table:
    def __init__(self, name, w, h, width_pt, fontsize):
        self.name = name
        self.doc = pdf.open()
        self.scale = width_pt / w
        self.page = self.doc.new_page(width=width_pt, height=h * self.scale)
        self.size = fontsize

    def rule(self, x, y, x2, y2, width=0.9):
        s = self.scale
        self.page.draw_line((s * x, s * y), (s * x2, s * y2), width=width * s, color=BLACK)

    def text(self, x, y, label, font=REGULAR, left=False, color=BLACK):
        length = pdf.get_text_length(label, fontname=font, fontsize=self.size)
        start = x if left else x - length / 2
        self.page.insert_text(
            (self.scale * start, self.scale * y),
            label,
            fontname=font,
            fontsize=self.size * self.scale,
            color=color,
        )
        return start + length

    def topk(self, x, y):
        end = self.text(x, y, "top-", BOLD, left=True)
        self.text(end, y, "k", ITALIC, left=True)

    def perf(self, x, y, value, best, latency):
        if value in (None, ""):
            return

        def display(v):
            return f"{float(v):.1f}" if latency else f"{float(v) / 1000:.1f}k"

        label = display(value)
        worse = best and (float(value) > float(best) if latency else float(value) < float(best))
        if not worse or label == display(best):
            self.text(x, y, label)
            return
        u = self.size
        end = self.text(x - 0.36 * u, y, label, color=RED)
        tail = end + 0.47 * u
        self.rule(tail, y - 0.68 * u, tail, y + 0.11 * u, 0.056 * u)
        for side in (-1, 1):
            self.rule(tail, y + 0.11 * u, tail + side * 0.18 * u, y - 0.06 * u, 0.056 * u)

    def save(self):
        self.doc.set_metadata({"title": f"GArena | SIFT-10M | {self.name}"})
        self.doc.save(OUT / (self.name + ".pdf"), garbage=4, deflate=True, no_new_id=True)
        self.doc.close()


def scoring():
    table = Table("table03", 625, 245, 240, 22.6)
    columns = [367, 474, 576]
    methods = ["SP", "PP", "SP+PP"]
    for y, width in [(1, 1.9), (40, 1.1), (244, 1.9)]:
        table.rule(0.5, y, 624.5, y, width)
    table.rule(313, 8, 313, 35, 1)
    table.rule(313, 47, 313, 239, 1)
    table.text(74, 28, "Metric", BOLD)
    table.topk(162, 28)
    table.text(269, 28, "Recall", BOLD)
    for x, method in zip(columns, methods):
        table.text(x, 28, method, BOLD)
    for i, row in enumerate(read_rows(table.name)):
        if row is None:
            continue
        latency = row["metric"] == "Latency"
        y = 67 + 27.3 * i
        table.text(74, y, "Latency (ms)" if latency else "QPS")
        table.text(162, y, row["topK"], left=True)
        table.text(269, y, row["recall"])
        values = [float(row[m]) for m in methods if row[m]]
        best = (min if latency else max)(values, default=None)
        for x, method in zip(columns, methods):
            table.perf(x, y, row[method], best, latency)
    table.save()


if __name__ == "__main__":
    scoring()
