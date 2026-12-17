#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
jobs="${BUILD_JOBS:-$(nproc)}"
make -C "${ROOT}" ae-build BUILD_JOBS="${jobs}"
