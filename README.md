# Experiment 7 — Profiling and GPU Utilization

**Repository:** [Parth-Karpe/PGC_Experiment_7](https://github.com/Parth-Karpe/PGC_Experiment_7)  
**Working directory:** `Experiment7/`

## Objective
Compare a sequential CUDA workload with an implementation that overlaps host/device transfers and GPU computation. The optimized implementation uses pinned host memory, two CUDA streams, double buffering, CUDA events, and non-blocking transfers.

## Repository contents
```text
Experiment7/
├── gpu_workload.py
├── analyze_trace.py
├── smi_baseline.csv
├── smi_optimized.csv
├── trace_baseline.json
├── trace_optimized.json
└── screenshots/
    ├── Baseline.png
    ├── Optimized.png
    ├── Comparison.png
    ├── Perfetto_baseline.png
    └── Perfetto_optimized.png
```

## Requirements
- Windows or Linux with an NVIDIA GPU and working NVIDIA driver
- Python 3.9+
- CUDA-enabled PyTorch build
- `nvidia-smi` available in the terminal

Install a PyTorch build compatible with the installed driver from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/). The scripts use PyTorch and its profiler; no separate CUDA extension compilation is required.

## Setup (Windows PowerShell)
```powershell
git clone https://github.com/Parth-Karpe/PGC_Experiment_7.git
cd PGC_Experiment_7\Experiment7

python --version
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```
The CUDA check must print `True` and a GPU name before running the workload.

## Run the baseline
Open two PowerShell terminals in `Experiment7`.

**Terminal 1 — sample GPU utilization**
```powershell
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv
```

**Terminal 2 — execute baseline**
```powershell
python gpu_workload.py --mode baseline --profile
```
When Python finishes, stop Terminal 1 with `Ctrl+C`. The workload exports `trace_baseline.json`.

## Analyze the baseline trace
```powershell
python analyze_trace.py trace_baseline.json
```

## Run the optimized workload
**Terminal 1**
```powershell
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_optimized.csv
```

**Terminal 2**
```powershell
python gpu_workload.py --mode optimized --profile
```
Stop the sampler with `Ctrl+C` after the Python process finishes. The workload exports `trace_optimized.json`.

## Compare traces
```powershell
python analyze_trace.py trace_baseline.json trace_optimized.json
```

Open [Perfetto](https://ui.perfetto.dev/), choose **Open trace file**, and load each trace JSON to inspect CPU/GPU tracks, memory-copy events, kernels, and overlap.

## Workload parameters
The script's defaults are:
- `--batches 200`
- `--rows 16384`
- `--cols 1024`
- `--reps 3`
- `--profile-batches 10`

Optional parameters can be supplied, for example:
```powershell
python gpu_workload.py --mode optimized --batches 100 --rows 8192 --profile
```
Use smaller `--rows` if GPU memory is insufficient. `--profile` profiles `profile-batches` (default 10) separately from the timed workload.

## Implementation notes
- `run_baseline()` uses pageable host batches, `.cuda()` transfers, the default stream, and blocking `.cpu()` result copies.
- `run_optimized()` allocates pinned host batches, uses a copy stream and a compute stream, maintains two device buffers, and coordinates buffer readiness/reuse with CUDA events.
- `compute()` performs repeated matrix multiplication (GEMM), ReLU, in-place multiply/add, and row-wise reduction.
- `analyze_trace.py` reads Chrome trace events. It merges kernel/copy intervals, estimates kernel busy time divided by the profiled window, calculates copy/kernel overlap, and counts kernel-to-kernel gaps greater than 50 microseconds.

## Results from the committed trace files
| Metric | Baseline | Optimized |
|---|---:|---:|
| Profiled window | 219.46 ms | 109.26 ms |
| Kernel busy time | 94.48 ms | 94.33 ms |
| Kernel busy / window | 43.1% | 86.3% |
| Copy busy time | 115.98 ms | 49.92 ms |
| Copy/kernel overlap | 0.00 ms | 38.38 ms |
| Idle gaps > 50 µs | 9 | 9 |
| Total duration of those gaps | 109.13 ms | 1.67 ms |

These values are computed from the committed `trace_baseline.json` and `trace_optimized.json`. They describe the **profiled trace window**, not the full timed run printed by `gpu_workload.py`. Do not label the profiled-window ratio as the end-to-end workload speedup.

The committed `nvidia-smi` logs contain 413 baseline samples and 183 optimized samples. Their full-capture means are 7.44% and 10.41%, respectively; these captures include long idle/startup periods, so they are not directly comparable as workload-only averages. The maximum sampled utilization was 82% baseline and 99% optimized.

## Troubleshooting
- **CUDA unavailable:** install the CUDA-enabled PyTorch wheel compatible with the system and verify `nvidia-smi`.
- **Out of memory:** reduce `--rows` (for example, 8192 or 4096).
- **No kernels in trace:** ensure `--profile` is supplied and CUDA is available; rerun after closing other GPU profiling sessions.
- **No visible overlap:** check that optimized mode is selected and inspect the CUDA stream tracks in Perfetto. Concurrency can also depend on the driver and GPU.
- **Different checksums:** compare the printed checksums from the two runs and investigate synchronization or workload changes before claiming equivalent output.

## Screenshots
The repository's original screenshots are in `screenshots/`. The report package also includes two charts generated from the committed profiler trace data. See `screenshots/SOURCE_SCREENSHOTS.md` for direct links to the five original GitHub images.
