import collections
import random

from graphs import (
    make_cycle, make_path, make_grid, make_binary_tree,
    make_scale_free, make_random_undirected, make_small_world,
    bfs_fwd, fmax, INF
)
from algorithms import ifub, exact_sum_sweep, naive
from benchmarks import run_benchmark

if __name__ == "__main__":
    SEP = "=" * 115

    print(SEP)
    print("  Graph Diameter Benchmark")
    print("  iFub (Crescenzi et al. TCS 2013)  vs  ExactSumSweep (Borassi et al. TCS 2015)")
    print(SEP)

    # ── 1. Correctness suite ─────────────────────────────────────────────────
    print("\n▶  Correctness suite — small / structured graphs")
    run_benchmark([
        make_cycle(10),
        make_cycle(25),
        make_path(20),
        make_path(50),
        make_grid(5, 5),
        make_grid(8, 8),
        make_grid(10, 10),
        make_binary_tree(4),
        make_binary_tree(5),
        make_binary_tree(6),
        make_scale_free(60,  mp=3, seed=1),
        make_scale_free(100, mp=3, seed=2),
        make_random_undirected(80,  200, seed=1),
        make_random_undirected(120, 400, seed=2),
        make_small_world(80,  k=4, p=0.05, seed=1),
        make_small_world(100, k=4, p=0.05, seed=2),
    ])

    # ── 2. Performance suite ─────────────────────────────────────────────────
    print("\n▶  Performance suite — medium graphs")
    run_benchmark([
        make_grid(20, 20),
        make_grid(30, 30),
        make_grid(40, 40),
        make_binary_tree(9),
        make_binary_tree(10),
        make_scale_free(500,  mp=3, seed=42),
        make_scale_free(1000, mp=3, seed=42),
        make_scale_free(2000, mp=3, seed=42),
        make_small_world(500,  k=6, p=0.05, seed=42),
        make_small_world(1000, k=6, p=0.05, seed=42),
        make_small_world(2000, k=6, p=0.05, seed=42),
        make_random_undirected(500,  2000, seed=42),
        make_random_undirected(1000, 5000, seed=42),
        make_path(300),
    ], run_naive_limit=2000)

    # ── 3. Large graphs (no naive) ───────────────────────────────────────────
    print("\n▶  Large graphs  (naive omitted — too slow)")
    run_benchmark([
        make_grid(50, 50),
        make_grid(100, 100),
        make_scale_free(5000,  mp=3, seed=7),
        make_scale_free(10000, mp=3, seed=7),
        make_small_world(5000,  k=6, p=0.05, seed=7),
        make_small_world(10000, k=6, p=0.05, seed=7),
        make_random_undirected(5000,  25000, seed=7),
        make_random_undirected(10000, 50000, seed=7),
        make_binary_tree(13),
        make_binary_tree(14),
    ], run_naive_limit=0)

    # ── 4. BFS-count scaling ─────────────────────────────────────────────────
    print("\n▶  BFS-count scaling with n (scale-free graphs)")
    print(f"  {'n':>7}  {'Naive':>8}  {'iFub':>8}  {'SumSwp':>8}  "
          f"{'iFub/N':>8}  {'SS/N':>8}")
    print("  " + "─" * 58)
    for n in [100, 200, 500, 1000, 2000, 3000, 5000]:
        g, _ = make_scale_free(n, mp=3, seed=99)
        if n <= 2000:
            _, _, bn = naive(g)
        else:
            bn = n  # proxy
        _, bi = ifub(g)
        _, _, bs = exact_sum_sweep(g)
        ri = f"{bn/bi:.1f}x" if bi else "--"
        rs = f"{bn/bs:.1f}x" if bs else "--"
        print(f"  {n:>7}  {bn:>8}  {bi:>8}  {bs:>8}  {ri:>8}  {rs:>8}")

    print("\n  Note: iFub uses O(N_{≥D/2}(u)) BFSs — very small for near-central u.")
    print("  SumSweep uses ~constant BFSs on hub graphs but more on others.")

    # ── 5. iFub starting strategy comparison ────────────────────────────────
    print("\n▶  iFub starting strategy comparison (4-Sweep-hd vs degree)")
    W = 22
    print(f"  {'Graph':<{W}} {'D':>4}  "
          f"{'4Sweep-hd BFS':>14}  {'hd-only BFS':>12}  {'random BFS':>11}")
    print("  " + "─" * 72)
    graphs_compare = [
        make_grid(15, 15),
        make_grid(25, 25),
        make_binary_tree(7),
        make_small_world(300, k=6, p=0.05, seed=1),
        make_small_world(600, k=6, p=0.05, seed=2),
        make_scale_free(300, mp=3, seed=1),
        make_scale_free(600, mp=3, seed=2),
        make_random_undirected(300, 1000, seed=1),
        make_random_undirected(600, 2500, seed=2),
    ]
    for g, name in graphs_compare:
        d_hd, b_hd = ifub(g, start_hd=True)

        # Degree-only: skip 4-Sweep, just use highest-degree node directly
        u_deg = max(range(g.n), key=lambda v: len(g.adj[v]))
        dist_u = bfs_fwd(g, u_deg)
        ecc_u  = fmax(dist_u)
        fringe = collections.defaultdict(list)
        for v, d in enumerate(dist_u):
            if d != INF: fringe[d].append(v)
        lb, ub, b_deg, i = ecc_u, 2*ecc_u, 1, ecc_u
        while ub - lb > 0:
            if i < 0: break
            Bi = 0
            for v in fringe.get(i, []):
                ecc_v = fmax(bfs_fwd(g, v)); b_deg += 1
                if ecc_v > Bi: Bi = ecc_v
            candidate = max(lb, Bi)
            if candidate > 2*(i-1):
                lb = candidate; break
            lb = max(lb, Bi); ub = 2*(i-1); i -= 1

        # Random start (3 trials, take median)
        b_rand_trials = []
        for seed in [11, 22, 33]:
            random.seed(seed)
            u_r = random.randrange(g.n)
            dist_ur = bfs_fwd(g, u_r); c = 1
            ecc_ur = fmax(dist_ur)
            fr2 = collections.defaultdict(list)
            for v, d2 in enumerate(dist_ur):
                if d2 != INF: fr2[d2].append(v)
            lb2, ub2, i2 = ecc_ur, 2*ecc_ur, ecc_ur
            while ub2 - lb2 > 0:
                if i2 < 0: break
                B2 = 0
                for v in fr2.get(i2, []):
                    ecc_v = fmax(bfs_fwd(g, v)); c += 1
                    if ecc_v > B2: B2 = ecc_v
                cand2 = max(lb2, B2)
                if cand2 > 2*(i2-1):
                    lb2 = cand2; break
                lb2 = max(lb2, B2); ub2 = 2*(i2-1); i2 -= 1
            b_rand_trials.append(c)
        b_rand = sorted(b_rand_trials)[1]  # median

        print(f"  {name:<{W}} {d_hd:>4}  "
              f"{b_hd:>14}  {b_deg:>12}  {b_rand:>11}")

    print()
    print("  4Sweep-hd uses 4 init BFSs + iFub iterations from near-central node.")
    print("  hd-only uses 1 init BFS from highest-degree node directly.")
    print("  random uses 1 init BFS from a random node (median of 3 runs).")
    print()
    print(SEP)
    print("  Algorithm summary:")
    print("  iFub      — fast for undirected connected graphs; only computes diameter")
    print("  SumSweep  — more general (directed, weakly connected); computes D+R")
    print(SEP)
