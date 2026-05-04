import time
from algorithms import naive, ifub, exact_sum_sweep

def run_benchmark(graphs, run_naive_limit=2000):
    """
    Print a comparison table.
    Naive is skipped for n > run_naive_limit (too slow) — marked as '--'.
    """
    W = 20
    print(f"\n{'Graph':<{W}} {'n':>6} {'m':>8}  "
          f"{'D':>4}  "
          f"{'N-BFS':>7} {'t_N':>7}  "
          f"{'iFub-BFS':>9} {'t_i':>7}  "
          f"{'SS-BFS':>7} {'t_SS':>7}  "
          f"{'iFub/N':>7} {'SS/N':>6}  Check")
    print("─" * 115)

    for g, name in graphs:
        # Naive
        if g.n <= run_naive_limit:
            t0 = time.perf_counter()
            d_n, r_n, bn = naive(g)
            tn = time.perf_counter() - t0
            naive_str  = f"{bn:>7} {tn:>7.3f}"
        else:
            d_n, r_n, bn, tn = None, None, None, None
            naive_str = f"{'--':>7} {'--':>7}"

        # iFub
        t0 = time.perf_counter()
        d_i, bi = ifub(g, k=0, start_hd=True)
        ti = time.perf_counter() - t0

        # ExactSumSweep
        t0 = time.perf_counter()
        d_s, r_s, bs = exact_sum_sweep(g)
        ts = time.perf_counter() - t0

        # Ratios vs naive
        ri = f"{bn/bi:.1f}x" if (bn and bi) else "--"
        rs = f"{bn/bs:.1f}x" if (bn and bs) else "--"

        # Correctness
        if d_n is not None:
            ok_d = "✓" if d_i == d_n and d_s == d_n else \
                   f"iFub:{d_i} SS:{d_s} true:{d_n}"
        else:
            ok_d = "✓" if d_i == d_s else f"iFub:{d_i} SS:{d_s}"

        print(f"{name:<{W}} {g.n:>6} {g.m:>8}  "
              f"{d_i:>4}  "
              f"{naive_str}  "
              f"{bi:>9} {ti:>7.3f}  "
              f"{bs:>7} {ts:>7.3f}  "
              f"{ri:>7} {rs:>6}  {ok_d}")

    print()
    print("N-BFS=naive BFS count | iFub-BFS/SS-BFS=algo BFS count | ratios vs naive")
    print("iFub only computes diameter; SS computes both diameter and radius.")
