
#Memory Layout Optimization in High-Performance Computing


import numpy as np
import time


# Experiment 1: Cache-Friendly vs Cache-Unfriendly Access

def cache_unfriendly_sum(matrix):
   
    total = 0.0
    rows, cols = matrix.shape
    for col in range(cols):
        for row in range(rows):
            total += matrix[row, col]
    return total


def cache_friendly_sum(matrix):
    
    total = 0.0
    rows, cols = matrix.shape
    for row in range(rows):
        for col in range(cols):
            total += matrix[row, col]
    return total


# Experiment 2: Pre-allocation vs In-loop Allocation

def repeated_allocation(n, iterations=500):
    
    results = []
    for _ in range(iterations):
        arr = np.zeros(n, dtype=np.float64)   # allocation inside loop
        arr += 1.0
        results.append(arr.sum())
    return results


def pre_allocated(n, iterations=500):
    
    arr = np.zeros(n, dtype=np.float64)       # single allocation
    results = []
    for _ in range(iterations):
        arr[:] = 0.0                           # reset without reallocating
        arr += 1.0
        results.append(arr.sum())
    return results


# Experiment 3: Copy vs View

def with_copy(matrix, n_ops=200):
    
    total = 0.0
    for _ in range(n_ops):
        sub = matrix[::2, ::2].copy()         # explicit copy
        total += sub.sum()
    return total


def with_view(matrix, n_ops=200):
    
    total = 0.0
    for _ in range(n_ops):
        sub = matrix[::2, ::2]                # view — no copy
        total += sub.sum()
    return total


# Benchmark runner


def benchmark(label, func, *args, runs=3):
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        result = func(*args)
        times.append(time.perf_counter() - t0)
    mean_ms = (sum(times) / runs) * 1000
    print(f"  {label:45s} {mean_ms:8.2f} ms")
    return mean_ms


def main():
    print("=" * 65)
    print("  Memory Management Optimization HPC Demo")
    print("  Gregory Cooper | MSCS-532-M80")
    print("=" * 65)

    # ---- Experiment 1 ----
    SIZE = 800
    matrix = np.random.rand(SIZE, SIZE)
    print(f"\n[1] Cache-Friendly vs Cache-Unfriendly Traversal ({SIZE}x{SIZE} matrix)")
    t_bad  = benchmark("Column-major (cache-unfriendly)", cache_unfriendly_sum, matrix)
    t_good = benchmark("Row-major    (cache-friendly)  ", cache_friendly_sum,   matrix)
    speedup = t_bad / t_good if t_good > 0 else float('inf')
    print(f"  >>> Speedup (cache-friendly / unfriendly): {speedup:.2f}x")

    # ---- Experiment 2 ----
    N, ITERS = 50_000, 500
    print(f"\n[2] In-loop Allocation vs Pre-allocation (n={N:,}, {ITERS} iters)")
    t_alloc   = benchmark("Repeated allocation (slow)", repeated_allocation, N, ITERS)
    t_prealloc = benchmark("Pre-allocated buffer (fast)", pre_allocated,     N, ITERS)
    speedup2 = t_alloc / t_prealloc if t_prealloc > 0 else float('inf')
    print(f"  >>> Speedup (pre-alloc / repeated): {speedup2:.2f}x")

    # ---- Experiment 3 ----
    BIG = 1200
    big_matrix = np.random.rand(BIG, BIG)
    print(f"\n[3] Array Copy vs View ({BIG}x{BIG} matrix, 200 ops)")
    t_copy = benchmark("With .copy() (extra allocation)", with_copy, big_matrix)
    t_view = benchmark("With view   (zero allocation) ", with_view, big_matrix)
    speedup3 = t_copy / t_view if t_view > 0 else float('inf')
    print(f"  >>> Speedup (view / copy): {speedup3:.2f}x")

    print("\n" + "=" * 65)
    print("  SUMMARY")
    print("=" * 65)
    print(f"  Experiment 1 (cache layout):        {speedup:.2f}x speedup")
    print(f"  Experiment 2 (allocation strategy): {speedup2:.2f}x speedup")
    print(f"  Experiment 3 (view vs copy):        {speedup3:.2f}x speedup")
    print()
    print("  All three patterns align with the HPC bug taxonomy:")
    print("  'Poor Memory Management' category (7% of confirmed bugs).")
    print("  Eliminating these patterns yields measurable, consistent")
    print("  performance gains without changing algorithmic complexity.")
    print("=" * 65)


if __name__ == "__main__":
    main()
