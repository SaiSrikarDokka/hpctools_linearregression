# Block 1 – Task 2: Profiling and Optimization of Linear Regression

**Course:** HPC Tools – Master in High Performance Computing (Academic Year 26/27)  
**Platform:** CESGA Finisterrae III (FT3)



## 1) Objective
The objective of this work is to profile and optimize the sequential Linear Regression solver via Normal Equations ($\hat{\beta} = (X^T X)^{-1} X^T y$) developed in Task 1 on CESGA's Finisterrae III (FT3) cluster.

The performance analysis follows a systematic three-stage methodology:

1. **Baseline Profiling & Cache Behavior:** Measure hardware performance counters (`perf stat`) and compiler auto-vectorization diagnostics on the initial sequential code to identify memory hierarchy and SIMD bottlenecks.
2. **Source-Level Optimizations:** Apply targeted loop transformations, matrix symmetry exploitation, and pointer-aliasing optimizations to eliminate cache thrashing and enable SIMD vectorization.
3. **Post-Optimization Profiling & Multi-Compiler Evaluation:** Verify hardware counter improvements (`perf stat`) and benchmark execution times across all three problem scenarios, two linear solvers, and three compilers (`gcc`, `icc`, and `icx`) using their highest optimization levels.


## 2) Methodology

All profiling runs and benchmarks were executed on a single compute core (`-c 1`) of the Finisterrae III (FT3) supercomputer at CESGA (`cesga/2020` software stack). To ensure clean compilation under strict ISO C11 (`-std=c11`) without modifying the original timing or random-number generation routines, POSIX timing definitions and `M_PI` were enabled via `-D_GNU_SOURCE -D_POSIX_C_SOURCE=200809L -DM_PI=3.14159265358979323846`.

### Problem Scenarios `(N, p)`

Three dataset configurations were evaluated to exercise different cache capacities and balance $O(Np^2)$ matrix multiplication against $O(p^3)$ linear system solving:

- **Scenario 1 — Small (`20,000 × 50`):** The design matrix $X$ occupies \~8.0 MB (fits inside L3 cache); runtime is dominated by $X^T X$ ($Np^2 = 5 \times 10^7$ vs. $p^3 = 1.25 \times 10^5$).
- **Scenario 2 — Medium (`50,000 × 300`):** The design matrix $X$ occupies \~120.0 MB (exceeds L3 cache capacity); runtime remains dominated by $X^T X$ ($Np^2 = 4.5 \times 10^9$ vs. $p^3 = 2.7 \times 10^7$).
- **Scenario 3 — Large (`2,000 × 2,000`):** The design matrix $X$ and the augmented solver matrix occupy \~32.0 MB each; $O(Np^2) = 8 \times 10^9$ and $O(p^3) = 8 \times 10^9$ contribute equally to total execution time.

### Linear Solvers Evaluated

- **Gaussian Elimination (`gaussian`):** Forward elimination with partial pivoting ($\approx \frac{2}{3}p^3$ floating-point operations) followed by back-substitution.
- **Gauss-Jordan Elimination (`gauss_jordan`):** Full row reduction above and below the pivot ($\approx p^3$ floating-point operations) to diagonalize the augmented system directly.

### Compilers & Optimization Flags

- **Compilers:** `gcc-12.3.0`, `icc 2021.3.0` (Intel Classic Compiler), and `icx 2021.3.0` (Intel LLVM-based Compiler).
- **Optimization Levels:**
  - `-O0`: Unoptimized reference.
  - `-O2 -march=native`: Intermediate optimization level targeting the FT3 host microarchitecture.
  - `-O3 -march=native`: High optimization level enabling aggressive loop transformations and SIMD auto-vectorization.
  - `-Ofast -march=native`: `-O3 -march=native` plus aggressive floating-point reassociation.

### Measurement & Profiling Tools

- **Compute Execution Time:** Measured using `clock_gettime(CLOCK_MONOTONIC)` via `timer.h` immediately before and after the three compute kernels (`compute_XtX`, `compute_Xty`, and the linear solver), excluding synthetic data generation. Each configuration was executed 3 times, and the mean execution time in milliseconds is reported.
- **Hardware Counters & Compiler Diagnostics:** Linux `perf stat` measured total wall time, retired instructions, instructions per cycle (IPC), L1 data cache misses, and Last-Level Cache (LLC) misses using `gcc-12.3.0 -O3 -march=native`, paired with GCC vectorization diagnostics (`-fopt-info-vec-optimized-missed`).


## 3) Baseline Profiling and Cache Behavior

To diagnose why the baseline implementation required nearly 20 seconds on Scenario 2 and 15.9–18.3 seconds on Scenario 3 even when compiled with `-O3 -march=native`, both solvers were profiled across all three scenarios using `perf stat`.

### 3.1) Baseline Hardware Performance Counters (`gcc-12.3.0 -O3 -march=native`)

| Scenario `(N, p)` | Solver | Total Wall Time (s) | Retired Instructions | IPC | L1 Data Misses | L1 Miss Rate | LLC Misses |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `20,000 × 50` | `gaussian` | 0.249 | 613.00M | 0.90 | 93.24M | 60.99% | 16.9k |
| `20,000 × 50` | `gauss_jordan` | 0.246 | 613.20M | 0.91 | 93.22M | 60.96% | 5.6k |
| `50,000 × 300` | `gaussian` | 19.598 | 39.16B | 0.72 | 8,900.59M | 90.97% | 696.59M |
| `50,000 × 300` | `gauss_jordan` | 19.629 | 39.19B | 0.72 | 8,902.75M | 90.91% | 704.26M |
| `2,000 × 2,000` | `gaussian` | 15.910 | 69.68B | 1.57 | 16,496.33M | 93.83% | 230.58M |
| `2,000 × 2,000` | `gauss_jordan` | 18.278 | 79.06B | 1.56 | 17,166.78M | 84.83% | 366.06M |

*(Note: `perf stat` records total process execution time, including synthetic data generation in `generate_data()`, which accounts for \~44 ms in Scenario 1 and \~550 ms in Scenario 2.)*

### 3.2) Cache Thrashing Diagnosis

- **Non-Unit-Stride Memory Access:** In the baseline `compute_XtX` (`gemm.c`) and `compute_Xty` (`gemv.c`) implementations, placing the observation index `i` in the innermost loop caused `X[i * p + a]` to stride across memory by `p` elements (`8 * p` bytes per step). Because `X` is stored in row-major order, consecutive iterations jumped across distinct 64-byte cache lines without reusing neighboring elements.
- **L1 & L3 Cache Saturation:** Even in Scenario 1 (`20,000 × 50`), where `X` (\~8 MB) fits in L3 cache, the stride-50 traversal produced a 60.99% L1 data miss rate. In Scenario 2 (`50,000 × 300`), where `X` (\~120 MB) exceeds L3 capacity, cache lines were evicted before reuse, resulting in a 90.97% L1 miss rate (`8.90B` misses) and 696.59M LLC misses, stalling execution down to 0.72 instructions per cycle (IPC). Scenario 3 (`2,000 × 2,000`) exhibited a 93.83% L1 miss rate (`16.50B` misses).

### 3.3) Baseline Auto-Vectorization Diagnostics

The dominant computational cost resides in two nested loop structures: the rank-1 outer-product accumulation in `compute_XtX` ($O(Np^2)$) and the row-elimination loops in the linear solvers ($O(p^3)$). Inspecting GCC's vectorization diagnostics (`-fopt-info-vec-optimized-missed`) on the baseline revealed three compiler bottlenecks:

- **Blocked SIMD in Matrix Kernels:** GCC rejected auto-vectorization on `gemm.c:23` and `gemv.c:19` (`not vectorized: complicated access pattern`) due to the stride-`p` indexing across rows of `X`.
- **Runtime Aliasing Checks in Solvers:** Although GCC vectorized the contiguous row-elimination loops in `gaussian.c` and `gauss_jordan.c`, it emitted `loop versioned for vectorization because of possible aliasing`, inserting runtime pointer-overlap checks because the augmented matrix pointer `aug` lacked `restrict`.
- **Unvectorized Back-Substitution:** The inner loop of back-substitution (`gaussian.c:96`) failed to vectorize (`complicated access pattern`) because it updated `beta[i]` directly in memory on each step, while the outer loop (`i = p - 1` down to `0`) has loop-carried dependencies.

## 4) Code Optimizations

To resolve the cache misses, redundant arithmetic, and missed auto-vectorization identified during baseline profiling, three targeted source-level optimizations were applied:

### 4.1) Optimization Steps Applied

1. **Loop Reordering for Spatial Locality (`gemm.c`, `gemv.c`):**
  - Moved the observation index `i` to the outermost loop (`i-a-b` in `compute_XtX` and `i-a` in `compute_Xty`) and hoisted row pointers (`Xi`, `XtXa`) with `restrict` qualifiers.
  - Converted all memory accesses in $X^T X$ and $X^T y$ into contiguous unit-stride streams, enabling hardware prefetchers to stream cache lines sequentially from memory.
2. **Matrix Symmetry Exploitation (`gemm.c`):**
  - Because $X^T X$ is symmetric ($A_{ab} = A_{ba}$), restricted the inner accumulation loop of `compute_XtX` to the upper triangle (`b = a; b < p`) and mirrored the lower triangle (`XtX[b * p + a] = XtX[a * p + b]`) once after accumulation, cutting floating-point operations and memory writes nearly in half.
3. **Pointer Aliasing (`restrict`) and Solver Loop-Invariant Cleanup (`gemm.c`, `gemv.c`, `gaussian.c`, `gauss_jordan.c`):**
  - **Eliminating Pointer Aliasing (`restrict` across all kernels):** Qualified matrix and row pointers with `restrict` to remove GCC's runtime overlap checks (loop versioning) and scalar fallback loops, unlocking pure AVX2 SIMD (`vfmadd231pd`) vectorization:
    - *Separate allocations (`gemm.c`, `gemv.c`):* Although `X`, `XtX`, and `Xty` reside in distinct `malloc` buffers, separate function compilation hides this from the optimizer; `restrict` explicitly guarantees non-overlapping input and output streams across millions of inner-loop entries.
    - *Disjoint slices of a shared buffer (`gaussian.c`, `gauss_jordan.c`):* Row pointers (`row_k`, `row_p`, `row_i`) reference the same augmented matrix `aug`, but loop bounds strictly enforce distinct rows (`i > k` in Gaussian elimination, `i != k` in Gauss-Jordan, and `pivot != k` during swaps), making `restrict` safe for non-overlapping row updates.
  - **Loop-Invariant Cleanup & Scalar Reduction (`gaussian.c`, `gauss_jordan.c`):** Hoisted row address offsets out of inner loops, precomputed `inv_pivot = 1.0 / row_k[k]` to eliminate repeated floating-point divisions, accumulated back-substitution in a scalar variable `sum`, and skipped already-zeroed columns (`j = k + 1 .. p`) in `gauss_jordan.c`.

### 4.2) Post-Optimization Vectorization Verification

Re-compiling with `gcc-12.3.0 -O3 -march=native -fopt-info-vec-optimized-missed` confirmed via the compiler vectorization report (`optimized: loop vectorized using 32 byte vectors`) that GCC now auto-vectorizes all dominant inner loops using 32-byte (AVX2) SIMD instructions across `gemm.c`, `gemv.c`, `gaussian.c` (including back-substitution), and `gauss_jordan.c`.


## 5) Post-Optimization Profiling and Multi-Compiler Results

### 5.1) Post-Optimization Hardware Performance Counters (`perf stat`)

Re-running `perf stat` (`gcc-12.3.0 -O3 -march=native`) on the optimized code confirms that the optimizations eliminated the memory hierarchy bottlenecks observed in the baseline:

| Scenario `(N, p)` | Solver | Total Wall Time (s) | Retired Instructions | IPC | L1 Data Misses | L1 Miss Rate | LLC Misses |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `20,000 × 50` | `gaussian` | 0.052 | 296.75M | 2.34 | 0.36M | 0.51% | 20.8k |
| `20,000 × 50` | `gauss_jordan` | 0.050 | 296.85M | 2.36 | 0.33M | 0.46% | 15.2k |
| `50,000 × 300` | `gaussian` | 1.251 | 7.22B | 2.14 | 320.17M | 16.02% | 0.37M |
| `50,000 × 300` | `gauss_jordan` | 1.250 | 7.23B | 2.14 | 320.70M | 16.02% | 0.38M |
| `2,000 × 2,000` | `gaussian` | 2.734 | 11.80B | 1.61 | 855.45M | 23.83% | 27.87M |
| `2,000 × 2,000` | `gauss_jordan` | 3.295 | 14.23B | 1.61 | 1,026.23M | 23.92% | 39.80M |

![Hardware Counter Profiling: Baseline vs. Optimized](figures/fig1_cache_and_ipc.png)

- **Cache Miss Reduction:** Compared to the baseline in Section 3.1, L1 data misses dropped by 257× in Scenario 1 (`60.99%` → `0.51%`) and 27.8× in Scenario 2 (`90.97%` → `16.02%`). In Scenario 2, absolute LLC misses dropped by 1,862× (`696.59M` → `374k`), demonstrating that unit-stride access allows hardware prefetchers to keep data in cache even when `X` exceeds L3 capacity.
- **Instruction Count & IPC Gains:** Matrix symmetry and SIMD vectorization reduced retired instructions by 5.4× in Scenario 2 (`39.16B` → `7.22B`) and 5.9× in Scenario 3 (`69.68B` → `11.80B`), while IPC nearly tripled from 0.72 to 2.14 in Scenario 2 and rose from 0.90 to 2.36 in Scenario 1.


### 5.2) Execution Time Across Compilers and Optimization Levels

The tables below report the mean compute-only execution time (in milliseconds, across 3 runs) on the optimized code, along with the compiler optimization speedup relative to `-O0`:

$$\text{Speedup} = \frac{t_{-O0}}{t_{\text{opt}}}$$

![Optimized Execution Time Across Compilers and Flags](figures/fig2_compiler_flags_time.png)

![Compiler Flag Speedup Relative to -O0](figures/fig3_flag_speedup.png)

#### `gcc-12.3.0`

| Scenario `(N, p)` | Solver | `-O0` (ms) | `-O2` (ms) | `-O3` (ms) | `-Ofast` (ms) | Speedup (`-O0` → `-Ofast`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `20,000 × 50` | `gaussian` | 90.00 | 16.00 | 8.00 | 7.00 | 12.86× |
| `20,000 × 50` | `gauss_jordan` | 88.67 | 16.33 | 8.00 | 7.00 | 12.67× |
| `50,000 × 300` | `gaussian` | 7,790.00 | 1,356.33 | 696.67 | 646.00 | 12.06× |
| `50,000 × 300` | `gauss_jordan` | 7,824.33 | 1,364.67 | 697.33 | 640.00 | 12.23× |
| `2,000 × 2,000` | `gaussian` | 23,246.33 | 5,111.67 | 2,831.00 | 2,760.33 | 8.42× |
| `2,000 × 2,000` | `gauss_jordan` | 27,932.67 | 6,356.33 | 3,562.33 | 3,500.00 | 7.98× |

- Execution time decreases monotonically with higher optimization flags across all configurations.
- Moving from `-O0` to `-O2 -march=native` yields a 4.4×–5.7× speedup via register allocation and scalar loop optimizations, while `-O3 -march=native` cuts runtime in half again (`1,356.33 ms` → `696.67 ms` on Scenario 2; `5,111.67 ms` → `2,831.00 ms` on Scenario 3) once full SIMD auto-vectorization engages. `-Ofast -march=native` adds a further \~2%–8% gain via floating-point reassociation.



#### `icc 2021.3.0`

| Scenario `(N, p)` | Solver | `-O0` (ms) | `-O2` (ms) | `-O3` (ms) | `-Ofast` (ms) | Speedup (`-O0` → Best) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `20,000 × 50` | `gaussian` | 82.00 | 7.00 | 7.00 | 7.00 | 11.71× |
| `20,000 × 50` | `gauss_jordan` | 82.33 | 7.00 | 7.00 | 7.00 | 11.76× |
| `50,000 × 300` | `gaussian` | 7,055.33 | 487.33 | 452.67 | 452.33 | 15.60× |
| `50,000 × 300` | `gauss_jordan` | 7,128.33 | 488.00 | 453.67 | 454.33 | 15.71× |
| `2,000 × 2,000` | `gaussian` | 19,939.33 | 2,516.33 | 2,498.33 | 2,529.00 | 7.98× |
| `2,000 × 2,000` | `gauss_jordan` | 24,859.33 | 3,225.67 | 3,230.67 | 3,148.00 | 7.90× |

- Unlike GCC, `icc` enables aggressive SIMD auto-vectorization already at `-O2 -march=native` (`487.33 ms` on Scenario 2 and `2,516.33 ms` on Scenario 3).
- `-O3` and `-Ofast` yield an additional \~7% speedup on Scenario 2 (`452.33 ms`), making `icc` the fastest compiler on the matrix-multiplication-heavy Scenario 2 (30% faster than `gcc` and 14% faster than `icx`).



#### `icx 2021.3.0`

| Scenario `(N, p)` | Solver | `-O0` (ms) | `-O2` (ms) | `-O3` (ms) | `-Ofast` (ms) | Speedup (`-O0` → Best) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `20,000 × 50` | `gaussian` | 71.00 | 8.00 | 8.00 | 9.00 | 8.88× |
| `20,000 × 50` | `gauss_jordan` | 71.00 | 8.00 | 8.00 | 9.00 | 8.88× |
| `50,000 × 300` | `gaussian` | 6,023.33 | 528.67 | 528.67 | 528.67 | 11.39× |
| `50,000 × 300` | `gauss_jordan` | 6,026.67 | 530.00 | 529.33 | 530.00 | 11.38× |
| `2,000 × 2,000` | `gaussian` | 18,142.67 | 2,358.67 | 2,374.00 | 2,352.33 | 7.71× |
| `2,000 × 2,000` | `gauss_jordan` | 21,893.00 | 3,001.67 | 3,054.67 | 2,950.33 | 7.42× |

- Like `icc`, the LLVM-based `icx` saturates loop vectorization by `-O2 -march=native`, maintaining virtually constant runtime across `-O2`, `-O3`, and `-Ofast` on Scenario 2 (`528.67 ms`).
- `icx` achieves the fastest execution times on Scenario 3 (`2,352.33 ms` for `gaussian` and `2,950.33 ms` for `gauss_jordan`), outperforming `icc` by \~6% and `gcc` by \~15% on the large $O(p^3)$ linear system solve.


### 5.3) End-to-End Baseline vs. Optimized Comparison & Solver Summary

The figures below illustrate the end-to-end execution speedup (`perf stat`, `gcc-12.3.0 -O3 -march=native`, including `generate_data()`) over the Task 1 baseline, as well as the best-flag head-to-head comparison across compilers and linear solvers:

![End-to-End Execution Time and Speedup](figures/fig4_baseline_vs_opt_end2end.png)

![Best-Flag Compiler and Solver Comparison](figures/fig5_best_compiler_solver.png)

- **End-to-End Speedup Over Task 1 Baseline:** The optimized implementation achieves 4.79×–4.92× end-to-end speedup on Scenario 1 (`0.249s → 0.052s`, where unmodified `generate_data()` now accounts for \~85% of total process runtime), 15.67×–15.70× on Scenario 2 (`19.60s → 1.25s`, eliminating L3 cache thrashing on the 120 MB design matrix), and 5.55×–5.82× on Scenario 3 (`15.91s → 2.73s` for `gaussian` and `18.28s → 3.30s` for `gauss_jordan`).
- **Compiler & Solver Summary:** Intel compilers (`icc` and `icx`) consistently outperform `gcc` across all high-optimization benchmarks (`icc` leads on matmul-bound Scenario 2 at `452.33 ms`; `icx` leads on solver-heavy Scenario 3 at `2,352.33 ms`). Between solvers, `gaussian` and `gauss_jordan` perform identically on Scenarios 1 and 2 where solver runtime is negligible (<5 ms), whereas on Scenario 3 (`p = 2,000`), `gaussian` is 20%–21% faster across all compilers (`2,352.33 ms` vs. `2,950.33 ms` on `icx -Ofast`), matching its $\approx \frac{2}{3}p^3$ vs. $\approx p^3$ operation complexity.

## 6) Conclusion

Combining unit-stride loop reordering, matrix symmetry exploitation, and explicit pointer disambiguation reduced L1 data misses by up to 257× and delivered up to a 15.7× end-to-end speedup on Finisterrae III. Among these changes, the `restrict` keyword played a key role in unlocking full hardware throughput. Even after fixing cache locality, C's aliasing rules force compilers to insert runtime overlap checks and scalar fallback paths whenever pointers might collide whether across separate heap allocations in `gemm.c` and `gemv.c` or disjoint row slices of the augmented matrix in `gaussian.c` and `gauss_jordan.c`. By guaranteeing non-overlapping memory streams, `restrict` eliminated millions of branch checks and enabled clean, unguarded 32-byte AVX2 SIMD vectorization across every dominant kernel.
