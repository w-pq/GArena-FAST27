# [FAST ’27 Artifact] GArena

Thank you for evaluating *Constructing Best-Performing Graph ANNS Index with GArena*.

**A full run takes about 22 hours on our server.** Please send your SSH public key and preferred time slot via HotCRP. Once we confirm access, start with [D.1](#d1-login-to-the-server-we-provide).

## Getting Started Instructions

### A. Abstract

GArena selects graph index construction parameters that maximize query throughput or minimize latency at a given top-*k* and recall target. The artifact includes the C++ implementation and scripts to build GArena, run the experiments, and plot the results.

**Scope.** The artifact supports three claims.

- *Major Claim 1.* Without pre-screening, GArena matches the best query performance of Grid Search in all 14 HNSW scenarios while reducing tuning time. (Table 1 and Figure 10)
- *Major Claim 2.* The interval-based cache uses bounded space and nearly matches the hit ratio of a global cache. A single writer further reduces cache access costs. (Figures 11–14 and 15d–e)
- *Major Claim 3.* Pre-screening combines subset performance and performance potential to reduce tuning time further. Query performance drops slightly in some scenarios. (Tables 1 and 3, Figures 11 and 15a–c)

These eight experiments cover all three claims. We omit the NSG and Vamana experiments in Table 2 (about 50 hours) and the SIFT-1B experiment in Table 4 (about 140 hours).

### B. Getting the source code

**Hosting.** [https://github.com/w-pq/GArena-FAST27](https://github.com/w-pq/GArena-FAST27)

On our server, the project is in `/home/wpq/GArena-FAST27` and the datasets are already configured. Run the build and evaluation scripts from the project root.

**Contents.**

```text
GArena-FAST27/
├── algorithms/
│   ├── faiss-garena/             HNSW and NSG
│   └── diskann-garena/           Vamana
├── garena/                       Parameter search and scoring
└── AE/
    ├── datasets.local.toml       Local dataset paths
    ├── scripts/
    │   ├── build.sh              Build the backends
    │   ├── hello_world.sh        Run the NSG example
    │   └── run_all.sh            Run all eight experiments
    ├── experiments/              Per-experiment scripts
    ├── shared/                   Data and utilities
    └── results/runs/<run-id>/
        ├── experiments/          Logs and CSV files
        └── report/               Report and individual plots
```

![GArena screens configurations on a subset and builds the selected indexes in parallel](readme-img/overview.png)

*Figure 7.* GArena first screens configurations on a subset, then builds the selected indexes in parallel on the full dataset. With pre-screening disabled, all configurations enter the second stage.

### C. Environment setup

**On our server, skip to [D.1](#d1-login-to-the-server-we-provide).** Follow this section only when setting up another machine.

**Hardware.** Our server has two AMD EPYC 9654 processors and 1 TB of memory. The scripts use 128 threads for index construction by default.

**Software.** The following commands assume Ubuntu 24.04 and Python 3.11 or later.

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake libopenblas-dev libabsl-dev time numactl python3-venv
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r AE/requirements.txt
```

Figure 13 requires permission to sample CPU cycles with `perf`. Table 1 requires LaTeX, MuPDF, and ImageMagick.

```bash
sudo apt-get install -y linux-tools-common linux-tools-$(uname -r)
sudo apt-get install -y texlive-latex-extra texlive-fonts-recommended mupdf-tools imagemagick
```

If `perf` requires `sudo`, set `GARENA_PERF_SUDO=1` in the environment and ensure `sudo -n perf` can run.

**Datasets.** Copy the example registry and set both `data_path` entries to absolute paths in the local copy.

```bash
cp AE/datasets.example.toml AE/datasets.local.toml
```

Each file begins with the vector count and dimension as two little-endian 32-bit unsigned integers. The remaining rows contain 128 `uint8` values per vector for SIFT-10M or 96 `float32` values per vector for DEEP-10M.

### D. Evaluate the artifact

#### D.1 Login to the server we provide

Once logged in, enter the project directory and activate the environment.

```bash
cd /home/wpq/GArena-FAST27
source .venv/bin/activate
```

#### D.2 Building GArena from source

Skip this step on our server. To build HNSW and NSG on another machine, run

```bash
./AE/scripts/build.sh
```

#### D.3 Hello-world example

Build a pair of NSG indexes from Figure 5(b) in parallel on SIFT-10M. This takes about 5 minutes on our server.

```bash
./AE/scripts/hello_world.sh
```

Both indexes have maximum degree *R* = 32. The writer uses search width *L* = 48 and the reader uses *L* = 40. A successful run produces output like this.

```text
GArena / NSG     SIFT-10M, 128 threads
Writer / Reader  (32, 48) -> (32, 40)
Cache hits       18,383,223,094 / 19,960,480,952
Hit rate         92.10%
```

The reader finds about 92% of the distances it needs in the writer’s cache.

## Detailed Instructions

### D.4 Run all experiments

**#1. Reproduce all figures and tables.** We recommend running all eight experiments together in a persistent terminal session. Allow about 22 hours and use a fresh ID for each run.

```bash
./AE/scripts/run_all.sh --run-id review-01
```

**#2. Reproduce selected figures and tables.** Choose a script from the table below. For example, to reproduce Figure 12 alone, run

```bash
./AE/scripts/fig12.sh --run-id review-02
```

A full run reuses Table 1 build times for Figures 10, 11, and 14. Running these experiments separately may take longer.

| Item | Script in [AE/scripts](AE/scripts) | Estimated time in a full run |
| --- | --- | ---: |
| Table 1 | `table01.sh` | 16 h |
| Figure 10 | `fig10.sh` | ≤ 30 min |
| Figure 11 | `fig11.sh` | ≤ 30 min |
| Figure 12 | `fig12.sh` | ≤ 30 min |
| Figure 13 | `fig13.sh` | ≤ 30 min |
| Table 3 | `table03.sh` | ≤ 30 min |
| Figure 14 | `fig14.sh` | 3.5 h |
| Figure 15 | `fig15.sh` | 1.5 h |

### D.5 Plot all figures

The scripts generate all plots automatically. For `review-01` on our server, open the combined report at

```text
/home/wpq/GArena-FAST27/AE/results/runs/review-01/report/report.pdf
```

The report presents all eight results in paper order. Individual PDFs and PNGs are in the same directory.

![Best QPS over time at recall 0.90 and 0.95 on SIFT-10M](readme-img/fig10.png)

*Figure 10.* Best query throughput as tuning progresses on SIFT-10M. At recall 0.90, GArena reaches 309.5k QPS in 22.5 minutes with pre-screening and 34.2 minutes without it.

### D.6 Detailed claims and verification

Compare the following values from the paper with the indicated pages of `report.pdf`. Timing results may vary by machine.

**Major Claim 1.** Without pre-screening, GArena matches the query performance of Grid Search in less time.

Sub-claims

- **Table 1.** GArena finds the best configuration in all 14 HNSW scenarios and cuts tuning time by 73–95%.
- **Figure 10.** On SIFT-10M at recall 0.90, GArena reaches the peak of 309.5k QPS in 34.2 minutes.

*Verification.* See pages 1–2.

**Major Claim 2.** The interval-based cache bounds memory use. A single writer reduces cache access costs.

Sub-claims

- **Figure 11.** At recall 0.90, caching alone eliminates 70% of distance calculations and cuts tuning time by 67%.
- **Figure 12.** The interval-based and global caches achieve hit ratios of 75% and 80%, respectively.
- **Figure 13.** The single-writer cache cuts tuning time by 48–55% relative to the multi-writer cache with read/write locks.
- **Figure 14.** Increasing the batch size from 1 to 10 cuts tuning time by 59–74%.
- **Figure 15d–e.** An interval size of 50 removes most barrier overhead. Even at 400, the cache occupies only a few MB.

*Verification.* See pages 3–5 and 7–8.

**Major Claim 3.** Combining subset performance and performance potential for pre-screening further reduces tuning time.

Sub-claims

- **Table 1.** With pre-screening, GArena reduces tuning time by 81–98% relative to Grid Search, with at most a 6.8% loss in query performance.
- **Figure 11.** Adding pre-screening to caching further reduces tuning time by 39%.
- **Table 3.** The combined score outperforms both individual scores in five of seven scenarios and ties both in the other two.
- **Figure 15a–c.** A 5% subset, a 50% retention ratio, and equal weights for the two scores yield 100% relative QPS on both datasets.

*Verification.* See pages 1, 3, 6, and 8.
