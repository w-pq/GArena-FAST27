from __future__ import annotations

import os
import platform
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path


SETTINGS = {"source": "perf", "event": "cycles", "hz": 99, "call_graph": "fp",
            "percent_limit": 0.5, "max_stack": 15, "mmap_pages": 512}


def check_support() -> list[str]:
    if platform.system() != "Linux" or not shutil.which("perf"):
        raise ValueError("Figure 13 requires Linux perf with access to cycles")
    perf = ["perf"]
    if os.environ.get("GARENA_PERF_SUDO") == "1":
        if not all(Path(p).is_file() for p in ("/usr/bin/perf", "/usr/bin/setpriv", "/usr/bin/sudo")):
            raise ValueError("The optional sudo mode requires perf, sudo and setpriv in /usr/bin")
        perf = ["/usr/bin/sudo", "-n", "/usr/bin/perf"]
    probe = subprocess.run([*perf, "stat", "-e", "cycles", "--", "/usr/bin/true"],
                           env={**os.environ, "LC_ALL": "C"}, capture_output=True, text=True)
    if probe.returncode or "<not " in probe.stderr:
        raise ValueError("Cannot count CPU cycles. Check perf permissions before Figure 13. "
                         + probe.stderr.strip())
    return perf


@contextmanager
def sample_backend(folder: Path, method: str):
    perf = check_support()
    folder = folder.resolve()
    data = folder / f"{method}.perf.data"
    report = folder / f"perf-{method}.txt"
    counts = folder / "producer-distances.txt"
    prefix = [*perf, "record", "-g", "--call-graph", SETTINGS["call_graph"],
              "-F", str(SETTINGS["hz"]), "-e", SETTINGS["event"],
              "--mmap-pages", str(SETTINGS["mmap_pages"]), "-o", str(data), "--"]
    if len(perf) > 1:
        prefix += ["/usr/bin/setpriv", "--reuid", str(os.getuid()), "--regid",
                   str(os.getgid()), "--init-groups", "--no-new-privs", "--reset-env"]
    prefix += ["/usr/bin/env", "OMP_DYNAMIC=FALSE", "GARENA_PACKED_SHARED_CACHE=1"]
    if method == "queue":
        prefix.append(f"GARENA_FIG13_PRODUCER_COUNTS={counts}")
    yield prefix
    if method == "queue" and not counts.is_file():
        raise ValueError("Missing producer counts. Run make ae-fig13 before collecting Figure 13.")
    with report.open("w") as stream:
        subprocess.run([*perf, "report", "-n", "--stdio", "--percent-limit",
                        str(SETTINGS["percent_limit"]), "--max-stack", str(SETTINGS["max_stack"]),
                        "--skip-empty", "-i", str(data)], stdout=stream, check=True)
