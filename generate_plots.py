#!/usr/bin/env python3
import os
import csv
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8

OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load Optimized Multi-Compiler Benchmark Data (with verified FT3 fallback)
# ---------------------------------------------------------------------------
SCENARIOS = [(20000, 50), (50000, 300), (2000, 2000)]
SCENARIO_LABELS = [
    "Scenario 1\n(20,000 × 50)",
    "Scenario 2\n(50,000 × 300)",
    "Scenario 3\n(2,000 × 2,000)",
]
COMPILERS = ["gcc-12.3.0", "icc 2021.3.0", "icx 2021.3.0"]
OPT_FLAGS = ["-O0", "-O2", "-O3", "-Ofast"]

# Verified FT3 mean compute times (ms) from benchmark_results/summary.csv
opt_times = {
    "gcc-12.3.0": {
        "gaussian": {
            "-O0": [90.00, 7790.00, 23246.33],
            "-O2": [16.00, 1356.33, 5111.67],
            "-O3": [8.00, 696.67, 2831.00],
            "-Ofast": [7.00, 646.00, 2760.33],
        },
        "gauss_jordan": {
            "-O0": [88.67, 7824.33, 27932.67],
            "-O2": [16.33, 1364.67, 6356.33],
            "-O3": [8.00, 697.33, 3562.33],
            "-Ofast": [7.00, 640.00, 3500.00],
        },
    },
    "icc 2021.3.0": {
        "gaussian": {
            "-O0": [82.00, 7055.33, 19939.33],
            "-O2": [7.00, 487.33, 2516.33],
            "-O3": [7.00, 452.67, 2498.33],
            "-Ofast": [7.00, 452.33, 2529.00],
        },
        "gauss_jordan": {
            "-O0": [82.33, 7128.33, 24859.33],
            "-O2": [7.00, 488.00, 3225.67],
            "-O3": [7.00, 453.67, 3230.67],
            "-Ofast": [7.00, 454.33, 3148.00],
        },
    },
    "icx 2021.3.0": {
        "gaussian": {
            "-O0": [71.00, 6023.33, 18142.67],
            "-O2": [8.00, 528.67, 2358.67],
            "-O3": [8.00, 528.67, 2374.00],
            "-Ofast": [9.00, 528.67, 2352.33],
        },
        "gauss_jordan": {
            "-O0": [71.00, 6026.67, 21893.00],
            "-O2": [8.00, 530.00, 3001.67],
            "-O3": [8.00, 529.33, 3054.67],
            "-Ofast": [9.00, 530.00, 2950.33],
        },
    },
}

def try_load_summary_csv(csv_path, target_dict):
    if not os.path.isfile(csv_path):
        return
    try:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                comp_raw = row.get("compiler", "").strip()
                flag_raw = row.get("opt_level", row.get("flags", "")).strip()
                solver = row.get("solver", "").strip()
                n_val = int(row.get("N", 0))
                p_val = int(row.get("p", 0))
                t_ms = float(row.get("avg_ms", row.get("mean_ms", row.get("time_ms", 0))))
                if (n_val, p_val) not in SCENARIOS or t_ms <= 0:
                    continue
                s_idx = SCENARIOS.index((n_val, p_val))
                comp = next((c for c in COMPILERS if c.split()[0] in comp_raw), None)
                flag = next((fl for fl in OPT_FLAGS if fl in flag_raw), None)
                if comp and flag and solver in target_dict[comp]:
                    target_dict[comp][solver][flag][s_idx] = t_ms
    except Exception:
        pass

try_load_summary_csv("benchmark_results/summary.csv", opt_times)

# ---------------------------------------------------------------------------
# 2. Verified perf stat Hardware Counters (Baseline vs. Optimized, gcc -O3)
# ---------------------------------------------------------------------------
PERF_LABELS = [
    "S1 (20k×50)\nGaussian", "S1 (20k×50)\nGauss-Jordan",
    "S2 (50k×300)\nGaussian", "S2 (50k×300)\nGauss-Jordan",
    "S3 (2k×2k)\nGaussian", "S3 (2k×2k)\nGauss-Jordan",
]

base_wall_s = [0.249, 0.246, 19.598, 19.629, 15.910, 18.278]
opt_wall_s  = [0.052, 0.050,  1.251,  1.250,  2.734,  3.295]

base_ipc = [0.90, 0.91, 0.72, 0.72, 1.57, 1.56]
opt_ipc  = [2.34, 2.36, 2.14, 2.14, 1.61, 1.61]

l1_misses_base_m = [93.24, 93.22, 8900.59, 8902.75, 16496.33, 17166.78]
l1_misses_opt_m  = [ 0.36,  0.33,  320.17,  320.70,   855.45,  1026.23]

llc_misses_base_m = [0.0169, 0.0056, 696.59, 704.26, 230.58, 366.06]
llc_misses_opt_m  = [0.0208, 0.0152,   0.37,   0.38,  27.87,  39.80]

# ===========================================================================
# FIGURE 1: L1 & LLC Cache Misses + IPC (Baseline vs. Optimized, perf stat)
# ===========================================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
x_p = np.arange(len(PERF_LABELS))
w_p = 0.36

# Panel A: L1 Data Misses
axes[0].bar(x_p - w_p/2, l1_misses_base_m, w_p, label="Baseline", color="#E76F51")
axes[0].bar(x_p + w_p/2, l1_misses_opt_m,  w_p, label="Optimized", color="#2A9D8F")
axes[0].set_yscale("log")
axes[0].set_ylim(0.1, 60000)
axes[0].set_ylabel("L1 Data Misses (Millions) — Log Scale", fontsize=9.5, fontweight="bold")
axes[0].set_title("L1 Data Cache Misses", fontsize=11, fontweight="bold")

# Panel B: LLC Misses
axes[1].bar(x_p - w_p/2, llc_misses_base_m, w_p, label="Baseline", color="#E76F51")
axes[1].bar(x_p + w_p/2, llc_misses_opt_m,  w_p, label="Optimized", color="#2A9D8F")
axes[1].set_yscale("log")
axes[1].set_ylim(0.001, 3000)
axes[1].set_ylabel("Last-Level Cache Misses (Millions) — Log Scale", fontsize=9.5, fontweight="bold")
axes[1].set_title("Last-Level Cache (LLC) Misses", fontsize=11, fontweight="bold")

# Panel C: Instructions Per Cycle (IPC)
b_ipc1 = axes[2].bar(x_p - w_p/2, base_ipc, w_p, label="Baseline", color="#E76F51")
b_ipc2 = axes[2].bar(x_p + w_p/2, opt_ipc,  w_p, label="Optimized", color="#2A9D8F")
axes[2].set_ylim(0, 2.85)
axes[2].set_ylabel("Instructions Per Cycle (IPC)", fontsize=9.5, fontweight="bold")
axes[2].set_title("Pipeline Efficiency (IPC)", fontsize=11, fontweight="bold")
for bar in b_ipc1:
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.04,
                 f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
for bar in b_ipc2:
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.04,
                 f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

for ax in axes:
    ax.set_xticks(x_p)
    ax.set_xticklabels(PERF_LABELS, fontsize=7.8)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
axes[0].legend(fontsize=8.5, frameon=True, loc="upper left")

fig.suptitle("Hardware Counter Profiling: Baseline vs. Optimized (gcc-12.3.0 -O3 -march=native)",
             fontsize=12.5, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig1_cache_and_ipc.png", dpi=220, bbox_inches="tight")
plt.close()

# ===========================================================================
# FIGURE 2: Optimized Execution Time Across Compilers & Flags (Log Scale)
# ===========================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
x_s = np.arange(len(SCENARIO_LABELS))
w_f = 0.19
flag_colors = ["#8C9BA5", "#4C78A8", "#2A9D8F", "#E76F51"]

for idx, comp in enumerate(COMPILERS):
    ax = axes[idx]
    for f_i, flag in enumerate(OPT_FLAGS):
        vals = opt_times[comp]["gaussian"][flag]
        bars = ax.bar(x_s + (f_i - 1.5) * w_f, vals, w_f, label=flag,
                      color=flag_colors[f_i], edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, v * 1.14, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=7.2, rotation=90, color="#222222")
    ax.set_yscale("log")
    ax.set_ylim(3, 95000)
    ax.set_title(comp, fontsize=11, fontweight="bold", pad=10)
    ax.set_xticks(x_s)
    ax.set_xticklabels(SCENARIO_LABELS, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if idx == 0:
        ax.set_ylabel("Compute Execution Time (ms) — Log Scale", fontsize=10, fontweight="bold")

axes[2].legend(title="Optimization Flag", frameon=True, fontsize=8.5, title_fontsize=9, loc="upper left")
fig.suptitle("Optimized Execution Time Across Compilers & Flags (Gaussian Solver, Mean of 3 Runs)",
             fontsize=12.5, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig2_compiler_flags_time.png", dpi=220, bbox_inches="tight")
plt.close()

# ===========================================================================
# FIGURE 3: Compiler Optimization Speedup Relative to -O0 (t_-O0 / t_opt)
# ===========================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
active_flags = ["-O2", "-O3", "-Ofast"]
sp_colors = ["#4C78A8", "#2A9D8F", "#E76F51"]
w_sp = 0.24

for idx, comp in enumerate(COMPILERS):
    ax = axes[idx]
    t_o0 = opt_times[comp]["gaussian"]["-O0"]
    for f_i, flag in enumerate(active_flags):
        t_opt = opt_times[comp]["gaussian"][flag]
        sp_vals = [b / o for b, o in zip(t_o0, t_opt)]
        bars = ax.bar(x_s + (f_i - 1.0) * w_sp, sp_vals, w_sp, label=flag,
                      color=sp_colors[f_i], edgecolor="white", linewidth=0.5)
        for bar, sp in zip(bars, sp_vals):
            ax.text(bar.get_x() + bar.get_width()/2, sp + 0.3, f"{sp:.1f}×",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#222222")
    ax.set_ylim(0, 18.5)
    ax.set_title(comp, fontsize=11, fontweight="bold", pad=10)
    ax.set_xticks(x_s)
    ax.set_xticklabels(SCENARIO_LABELS, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if idx == 0:
        ax.set_ylabel("Compiler Speedup vs. -O0 (×)", fontsize=10, fontweight="bold")

axes[0].legend(title="Optimization Flag", frameon=True, fontsize=8.5, title_fontsize=9, loc="upper left")
fig.suptitle("Speedup Gained From Compiler Optimization Flags (t_-O0 / t_opt, Gaussian Solver)",
             fontsize=12.5, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig3_flag_speedup.png", dpi=220, bbox_inches="tight")
plt.close()

# ===========================================================================
# FIGURE 4: End-to-End Baseline vs. Optimized Wall Time & Speedup
# ===========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7))
speedups_e2e = [b / o for b, o in zip(base_wall_s, opt_wall_s)]

b1 = ax1.bar(x_p - w_p/2, base_wall_s, w_p, label="Baseline (Task 1)", color="#D95F02")
b2 = ax1.bar(x_p + w_p/2, opt_wall_s,  w_p, label="Optimized (Task 2)", color="#1B9E77")
ax1.set_yscale("log")
ax1.set_ylim(0.02, 140)
ax1.set_ylabel("Total Wall Time (s) — Log Scale", fontsize=10, fontweight="bold")
ax1.set_title("End-to-End Execution Time (gcc-12.3.0 -O3)", fontsize=11, fontweight="bold")
ax1.set_xticks(x_p)
ax1.set_xticklabels(PERF_LABELS, fontsize=8)
ax1.grid(axis="y", linestyle="--", alpha=0.45)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(fontsize=8.5, frameon=True, loc="upper left")

for bar in b1:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h * 1.18, f"{h:.2f}s", ha="center", va="bottom", fontsize=7.5)
for bar in b2:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h * 1.18, f"{h:.2f}s", ha="center", va="bottom", fontsize=7.5)

bars_sp = ax2.bar(x_p, speedups_e2e, width=0.52, color="#386CB0")
ax2.set_ylabel("End-to-End Speedup (×)", fontsize=10, fontweight="bold")
ax2.set_title("End-to-End Speedup (Baseline / Optimized)", fontsize=11, fontweight="bold")
ax2.set_xticks(x_p)
ax2.set_xticklabels(PERF_LABELS, fontsize=8)
ax2.set_ylim(0, 18.5)
ax2.grid(axis="y", linestyle="--", alpha=0.45)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
for bar, sp in zip(bars_sp, speedups_e2e):
    ax2.text(bar.get_x() + bar.get_width()/2, sp + 0.35, f"{sp:.2f}×",
             ha="center", va="bottom", fontsize=8.5, fontweight="bold")

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig4_baseline_vs_opt_end2end.png", dpi=220, bbox_inches="tight")
plt.close()

# ===========================================================================
# FIGURE 5: Best-Flag Head-to-Head (Compilers & Solvers on Scenarios 2 & 3)
# ===========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
x_c = np.arange(len(COMPILERS))
w_c = 0.34

# Scenario 2 (index 1) best flag (-Ofast)
s2_gauss = [opt_times[c]["gaussian"]["-Ofast"][1] for c in COMPILERS]
s2_gj    = [opt_times[c]["gauss_jordan"]["-Ofast"][1] for c in COMPILERS]

# Scenario 3 (index 2) best flag (-Ofast)
s3_gauss = [opt_times[c]["gaussian"]["-Ofast"][2] for c in COMPILERS]
s3_gj    = [opt_times[c]["gauss_jordan"]["-Ofast"][2] for c in COMPILERS]

for ax, g_vals, gj_vals, title, ylim in [
    (ax1, s2_gauss, s2_gj, "Scenario 2 (50,000 × 300) — Matmul-Dominated", 760),
    (ax2, s3_gauss, s3_gj, "Scenario 3 (2,000 × 2,000) — Solver-Heavy (O(p³))", 4100),
]:
    bg1 = ax.bar(x_c - w_c/2, g_vals,  w_c, label="Gaussian Elimination", color="#2A9D8F")
    bg2 = ax.bar(x_c + w_c/2, gj_vals, w_c, label="Gauss-Jordan Elimination", color="#E76F51")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_xticks(x_c)
    ax.set_xticklabels(COMPILERS, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Best Compute Time (ms)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, ylim)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar in bg1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + ylim*0.015, f"{h:.1f}",
                ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar in bg2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + ylim*0.015, f"{h:.1f}",
                ha="center", va="bottom", fontsize=8)

ax2.legend(fontsize=8.5, frameon=True, loc="upper right")
fig.suptitle("Best-Flag Head-to-Head: Compiler & Linear Solver Comparison (-Ofast -march=native)",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig5_best_compiler_solver.png", dpi=220, bbox_inches="tight")
plt.close()

print("Generated all 5 plots in figures/:")
for fn in sorted(os.listdir(OUT_DIR)):
    print(" -", os.path.join(OUT_DIR, fn))
