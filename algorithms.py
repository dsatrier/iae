import collections
import random
from graphs import INF, bfs_fwd, bfs_bwd, fmax, argmax_finite, midpoint

def naive(g):
    """
    Exact diameter by BFS from every vertex.
    Also returns radius (min eccentricity over vertices with out-degree > 0).
    """
    V_prime = [v for v in range(g.n) if g.adj[v]] or list(range(g.n))
    vp = set(V_prime)
    diam, rad, cnt = 0, INF, 0
    for v in range(g.n):
        ecc = fmax(bfs_fwd(g, v))
        cnt += 1
        if ecc > diam: diam = ecc
        if v in vp and ecc < rad: rad = ecc
    return diam, (int(rad) if rad != INF else 0), cnt


def four_sweep(g, start_hd=True):
    """
    Algorithm 2 from Crescenzi et al. (2013).

    Performs exactly 4 BFSs to find:
      - a near-central starting node u for iFub
      - an initial lower bound lb on the diameter
    """
    bfs_count = 0

    if start_hd:
        r1 = max(range(g.n), key=lambda v: len(g.adj[v]))
    else:
        r1 = random.randrange(g.n)

    d_r1 = bfs_fwd(g, r1);  bfs_count += 1
    a1   = argmax_finite(d_r1)
    
    d_a1 = bfs_fwd(g, a1);  bfs_count += 1
    ecc_a1 = fmax(d_a1)
    b1   = argmax_finite(d_a1)

    r2 = midpoint(d_a1, a1)

    d_r2 = bfs_fwd(g, r2);  bfs_count += 1
    a2   = argmax_finite(d_r2)

    d_a2 = bfs_fwd(g, a2);  bfs_count += 1
    ecc_a2 = fmax(d_a2)
    b2   = argmax_finite(d_a2)

    u  = midpoint(d_a2, a2)
    lb = max(ecc_a1, ecc_a2)

    return u, lb, bfs_count


def ifub(g, k=0, start_hd=True):
    """
    iFub algorithm — Crescenzi, Grossi, Habib, Lanzi, Marino (TCS 2013).
    Computes the exact diameter of a connected undirected graph.
    """
    n = g.n
    if n == 0:
        return 0, 0

    u, lb, bfs_count = four_sweep(g, start_hd=start_hd)

    dist_u = bfs_fwd(g, u)
    bfs_count += 1
    ecc_u = fmax(dist_u)

    fringe = collections.defaultdict(list)
    for v, d in enumerate(dist_u):
        if d != INF:
            fringe[d].append(v)

    lb = max(lb, ecc_u)
    ub = 2 * ecc_u
    i = ecc_u

    while ub - lb > k:
        if i < 0:
            break

        level_nodes = fringe.get(i, [])
        Bi = 0
        for v in level_nodes:
            ecc_v = fmax(bfs_fwd(g, v))
            bfs_count += 1
            if ecc_v > Bi:
                Bi = ecc_v

        candidate = max(lb, Bi)
        if candidate > 2 * (i - 1):
            return candidate, bfs_count

        lb = max(lb, Bi)
        ub = 2 * (i - 1)
        i -= 1

    return lb, bfs_count


def exact_sum_sweep(g, k_heuristic=6):
    """
    ExactSumSweep — Borassi, Crescenzi, Habib, Kosters, Marino, Takes (TCS 2015).
    Computes both diameter and radius of a directed (or undirected) graph.
    """
    n = g.n
    if n == 0:
        return 0, 0, 0

    V_prime = [v for v in range(n) if g.adj[v]] or list(range(n))

    LF = [0] * n;  UF = [n] * n
    LB = [0] * n;  UB = [n] * n
    SF = [0.0] * n
    SB = [0.0] * n

    F_done = set()
    B_done = set()
    DL = 0
    RU = n
    cnt = 0

    def do_fwd(src):
        nonlocal DL, cnt
        if src in F_done:
            return LF[src]
        dist = bfs_fwd(g, src)
        cnt += 1
        F_done.add(src)
        ecc = fmax(dist)
        LF[src] = UF[src] = ecc
        DL = max(DL, ecc)
        for x in range(n):
            dx = dist[x]
            if dx != INF:
                SB[x] += dx
                if dx > LB[x]:  LB[x] = dx
                ub = dx + ecc
                if ub < UF[x]:  UF[x] = ub
        return ecc

    def do_bwd(src):
        nonlocal DL, cnt
        if src in B_done:
            return LB[src]
        dist = bfs_bwd(g, src)
        cnt += 1
        B_done.add(src)
        ecc = fmax(dist)
        LB[src] = UB[src] = ecc
        DL = max(DL, ecc)
        for x in range(n):
            dx = dist[x]
            if dx != INF:
                SF[x] += dx
                if dx > LF[x]:  LF[x] = dx
                ub = dx + ecc
                if ub < UB[x]:  UB[x] = ub
        return ecc

    def update_RU():
        nonlocal RU
        for v in V_prime:
            if UF[v] < RU:
                RU = UF[v]

    s0 = max(range(n), key=lambda v: len(g.adj[v]))
    do_fwd(s0)

    for i in range(2, k_heuristic):
        if i % 2 == 1:
            cands = [v for v in range(n) if v not in F_done]
            if not cands: break
            do_fwd(max(cands, key=lambda v: SB[v]))
        else:
            cands = [v for v in range(n) if v not in B_done]
            if not cands: break
            do_bwd(max(cands, key=lambda v: SF[v]))

    center = min(V_prime, key=lambda v: SF[v])
    ecc_c  = do_fwd(center)
    RU = min(RU, ecc_c)
    update_RU()

    def diam_ok():
        return DL >= max(UF) and DL >= max(UB)

    def rad_ok():
        return RU <= min(LF[v] for v in V_prime)

    for _ in range(n * 3):
        if diam_ok() and rad_ok():
            break

        if not diam_ok():
            open_d = [v for v in range(n) if UF[v] > DL]
            if open_d:
                do_fwd(max(open_d, key=lambda v: (UF[v], SB[v])))
            open_b = [v for v in range(n) if UB[v] > DL]
            if open_b:
                do_bwd(max(open_b, key=lambda v: (UB[v], SF[v])))

        if not rad_ok():
            open_r = [v for v in V_prime if LF[v] < RU]
            if open_r:
                best_r = min(open_r, key=lambda v: UF[v])
                ecc_r  = do_fwd(best_r)
                if ecc_r < RU:
                    RU = ecc_r
            update_RU()

    return DL, RU, cnt
