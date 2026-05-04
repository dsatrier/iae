import collections
import time
from graphs import Graph
from algorithms import ifub, exact_sum_sweep

def load_edgelist(filename):
    print(f"Loading {filename}...")
    edges = set()
    max_v = 0
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            u, v = map(int, line.split())
            if u != v:
                edges.add((min(u, v), max(u, v)))
            if u > max_v: max_v = u
            if v > max_v: max_v = v
    
    n = max_v + 1
    g = Graph(n)
    for u, v in edges:
        g.add_undirected_edge(u, v)
        
    print(f"Loaded graph with {g.n} nodes and {len(edges)} undirected edges.")
    return g

def main():
    g = load_edgelist("facebook_combined.txt")
    
    print("\nRunning iFub...")
    t0 = time.perf_counter()
    d_i, bi = ifub(g, k=0, start_hd=True)
    ti = time.perf_counter() - t0
    print(f"iFub: Diameter = {d_i}, BFS count = {bi}, Time = {ti:.3f}s")
    
    print("\nRunning ExactSumSweep...")
    t0 = time.perf_counter()
    d_s, r_s, bs = exact_sum_sweep(g)
    ts = time.perf_counter() - t0
    print(f"ExactSumSweep: Diameter = {d_s}, Radius = {r_s}, BFS count = {bs}, Time = {ts:.3f}s")
    
if __name__ == "__main__":
    main()
