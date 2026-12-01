#!/bin/bash
#SBATCH --job-name=linreg-prof-base
#SBATCH -p short
#SBATCH -t 00:15:00
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -e

module purge
module load cesga/2020
module load gcc/12.3.0

mkdir -p profiling_baseline

# 1. Build baseline with -O3 -march=native -g and save vectorization report
gcc -O3 -march=native -g -std=c11 \
    -D_GNU_SOURCE \
    -D_POSIX_C_SOURCE=200809L \
    -DM_PI=3.14159265358979323846 \
    -fopt-info-vec-optimized-missed=profiling_baseline/vec_report_gcc.txt \
    linreg.c gemm.c gemv.c gaussian.c gauss_jordan.c rng.c \
    -o linreg_base -lm

# 2. Run perf stat on all 3 configs
EVENTS="cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,LLC-loads,LLC-load-misses"

echo "=== Config 1: 20000 x 50 (gaussian) ==="
perf stat -e $EVENTS ./linreg_base 20000 50 42 gaussian \
    2> profiling_baseline/perf_c1_gauss.txt

echo "=== Config 1: 20000 x 50 (gauss_jordan) ==="
perf stat -e $EVENTS ./linreg_base 20000 50 42 gauss_jordan \
    2> profiling_baseline/perf_c1_gj.txt

echo "=== Config 2: 50000 x 300 (gaussian) ==="
perf stat -e $EVENTS ./linreg_base 50000 300 42 gaussian \
    2> profiling_baseline/perf_c2_gauss.txt

echo "=== Config 2: 50000 x 300 (gauss_jordan) ==="
perf stat -e $EVENTS ./linreg_base 50000 300 42 gauss_jordan \
    2> profiling_baseline/perf_c2_gj.txt

echo "=== Config 3: 2000 x 2000 (gaussian) ==="
perf stat -e $EVENTS ./linreg_base 2000 2000 42 gaussian \
    2> profiling_baseline/perf_c3_gauss.txt

echo "=== Config 3: 2000 x 2000 (gauss_jordan) ==="
perf stat -e $EVENTS ./linreg_base 2000 2000 42 gauss_jordan \
    2> profiling_baseline/perf_c3_gj.txt