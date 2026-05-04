import collections
import random

INF = float('inf')

class Graph:
    """
    Directed graph with forward + backward adjacency lists.
    For undirected graphs, add_edge should be called twice (u→v and v→u),
    or use add_undirected_edge.
    """
    def __init__(self, n):
        self.n    = n
        self.adj  = [[] for _ in range(n)]   # forward
        self.radj = [[] for _ in range(n)]   # backward

    def add_edge(self, u, v):
        self.adj[u].append(v)
        self.radj[v].append(u)

    def add_undirected_edge(self, u, v):
        self.add_edge(u, v)
        self.add_edge(v, u)

    @property
    def m(self):
        return sum(len(x) for x in self.adj)

def bfs_fwd(g, src):
    """Forward BFS; returns dist array (INF = unreachable)."""
    d = [INF] * g.n
    d[src] = 0
    q = collections.deque([src])
    while q:
        u = q.popleft()
        for v in g.adj[u]:
            if d[v] == INF:
                d[v] = d[u] + 1
                q.append(v)
    return d

def bfs_bwd(g, src):
    """Backward BFS; dist[v] = shortest path length from v to src."""
    d = [INF] * g.n
    d[src] = 0
    q = collections.deque([src])
    while q:
        u = q.popleft()
        for v in g.radj[u]:
            if d[v] == INF:
                d[v] = d[u] + 1
                q.append(v)
    return d

def fmax(dist):
    """Max of finite values in a distance array, or 0 if all infinite."""
    return max((x for x in dist if x != INF), default=0)

def argmax_finite(dist):
    """Index of max finite value in dist."""
    best_v, best_d = 0, -1
    for v, d in enumerate(dist):
        if d != INF and d > best_d:
            best_d = d
            best_v = v
    return best_v

def midpoint(dist, src):
    """
    Return the node at distance ⌊ecc(src)/2⌋ along the longest path from src.
    We reconstruct the path via BFS parent pointers.
    """
    n = len(dist)
    ecc = fmax(dist)
    target = ecc // 2
    candidates = [v for v, d in enumerate(dist) if d == target]
    return candidates[0] if candidates else src

def make_grid(rows, cols):
    """2-D grid graph (undirected)."""
    g = Graph(rows * cols)
    for r in range(rows):
        for c in range(cols):
            v = r * cols + c
            if c + 1 < cols: g.add_undirected_edge(v, v + 1)
            if r + 1 < rows: g.add_undirected_edge(v, v + cols)
    return g, f"Grid-{rows}x{cols}"

def make_path(n):
    """Undirected path."""
    g = Graph(n)
    for i in range(n - 1): g.add_undirected_edge(i, i + 1)
    return g, f"Path-{n}"

def make_cycle(n):
    """Undirected cycle."""
    g = Graph(n)
    for i in range(n): g.add_undirected_edge(i, (i + 1) % n)
    return g, f"Cycle-{n}"

def make_binary_tree(depth):
    """Complete binary tree (undirected)."""
    n = 2 ** (depth + 1) - 1
    g = Graph(n)
    for i in range(n):
        for child in (2*i+1, 2*i+2):
            if child < n: g.add_undirected_edge(i, child)
    return g, f"BinTree-d{depth}"

def make_random_undirected(n, m, seed=42):
    """Erdős–Rényi random undirected graph."""
    random.seed(seed)
    g = Graph(n)
    edges = set()
    while len(edges) < min(m, n*(n-1)//2):
        u, v = sorted(random.sample(range(n), 2))
        if (u, v) not in edges:
            edges.add((u, v))
            g.add_undirected_edge(u, v)
    return g, f"Random-{n}-{m}"

def make_scale_free(n, mp=3, seed=42):
    """Barabási–Albert preferential attachment (undirected)."""
    random.seed(seed)
    g = Graph(n)
    deg = [0] * n
    init = min(mp + 1, n)
    for i in range(init):
        for j in range(i):
            g.add_undirected_edge(i, j)
            deg[i] += 1; deg[j] += 1
    for new in range(init, n):
        total = sum(deg[:new]) or 1
        tgt, tries = set(), 0
        while len(tgt) < mp and tries < 10*n:
            tries += 1
            r, cum = random.uniform(0, total), 0
            for v in range(new):
                cum += deg[v]
                if cum >= r:
                    tgt.add(v); break
        for t in tgt:
            g.add_undirected_edge(new, t)
            deg[new] += 1; deg[t] += 1
    return g, f"ScaleFree-{n}"

def make_small_world(n, k=4, p=0.1, seed=42):
    """Watts–Strogatz small-world (undirected)."""
    random.seed(seed)
    g = Graph(n)
    edges = set()
    def add(u, v):
        if u != v and (min(u,v), max(u,v)) not in edges:
            edges.add((min(u,v), max(u,v)))
            g.add_undirected_edge(u, v)
    for i in range(n):
        for j in range(1, k//2 + 1):
            add(i, (i+j) % n)
    all_edges = list(edges)
    for u, v in all_edges:
        if random.random() < p:
            w = random.randrange(n)
            add(u, w)
    return g, f"SmallWorld-{n}"
