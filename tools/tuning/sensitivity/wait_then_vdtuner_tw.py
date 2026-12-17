#!/usr/bin/env python3
"""Start the 25-config random-init T/W job after a given PID exits.

Polling uses /proc/<pid> so this waiter cannot match itself the way
pgrep -f on a script path can.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "AE/results/runs/sensitivity/fig15" / "sift10m-vdtuner-tw-25-random"
LOG = OUT / "nohup.log"
SCRIPT = REPO / "tools/tuning/sensitivity" / "run_vdtuner_tw.py"


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: wait_then_vdtuner_tw.py PID", file=sys.stderr)
        return 2
    pid = int(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    proc_path = Path(f"/proc/{pid}")
    with LOG.open("a", encoding="utf-8") as log:
        log.write(f"[waiter] waiting for pid={pid}\n")
        log.flush()
        while proc_path.exists():
            time.sleep(30)
        log.write("[waiter] predecessor exited; starting T/W 25-random\n")
        log.flush()
        with LOG.open("a", encoding="utf-8") as child_log:
            proc = subprocess.Popen(
                [sys.executable, "-u", str(SCRIPT), "--output-dir", str(OUT)],
                cwd=str(REPO),
                stdout=child_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        log.write(f"[waiter] started pid={proc.pid}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
