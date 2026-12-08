"""Exact 0/1 knapsack solver (pure Python 3.13 stdlib, no network).

Reads the single batch file in /input, writes one answer per case to
/output/<id>.out (same <id> as the input file). Standard input is closed
and standard output is not read, so all I/O is through those files.

For every case the rules guarantee at least one of four bounds, each with
a fast exact method (n counts usable items, weight <= W, value > 0):
  (1) n * W <= 2,000,000            -> DP over capacities
  (2) n * total value <= 2,000,000  -> DP over values
  (3) n <= 30                       -> meet in the middle
  (4) every usable item fits        -> their total value
The solver checks (4) first, then picks the cheapest of (1)/(2)/(3).
A Pareto-frontier method is kept as a safety net for any case that
meets none of the four (the rules say there is none).
"""

from bisect import bisect_right

_CAP = 2_000_000


def dp_capacity(items, W):
    """Max value, DP over capacities. dp[w] = best value with weight <= w,
    so the loop must run over the whole range: values propagate upward
    through the capacity index (a subset of weight 5 counts for w = 36
    too), and cutting the loop short would lose that propagation."""
    dp = [0] * (W + 1)
    for wt, val in items:
        for w in range(W, wt - 1, -1):
            nv = dp[w - wt] + val
            if nv > dp[w]:
                dp[w] = nv
    return dp[W]


def dp_value(items, tot_v, W):
    """Max value, DP over values: dp[v] = min weight achieving value v."""
    INF = 10 ** 30
    dp = [INF] * (tot_v + 1)
    dp[0] = 0
    lim = 0
    for wt, val in items:
        lim = min(tot_v, lim + val)
        for v in range(lim, val - 1, -1):
            nw = dp[v - val] + wt
            if nw < dp[v]:
                dp[v] = nw
    for v in range(tot_v, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def _subsets(part, W):
    subs = [(0, 0)]
    for wt, val in part:
        subs += [(w + wt, v + val) for w, v in subs if w + wt <= W]
    return subs


def mitm(items, W):
    """Meet in the middle for n <= 30."""
    half = len(items) // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    right.sort(key=lambda p: p[0])
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def pareto(items, W):
    """Exact fallback: keep the nondominated (weight, value) frontier."""
    frontier = [(0, 0)]
    for wt, val in items:
        cand = [(w + wt, v + val) for w, v in frontier if w + wt <= W]
        merged = sorted(frontier + cand)
        new = []
        best_v = -1
        for w, v in merged:
            if v > best_v:
                new.append((w, v))
                best_v = v
        frontier = new
    return frontier[-1][1]


def solve_one(n, W, it):
    """Solve one case; it is an int iterator positioned after N and W."""
    items = []
    tot_w = 0
    tot_v = 0
    for _ in range(n):
        w = next(it)
        v = next(it)
        if w <= W and v > 0:
            items.append((w, v))
            tot_w += w
            tot_v += v
    if not items or W == 0:
        return 0
    if tot_w <= W:
        return tot_v
    m = len(items)
    cap_cost = m * W
    val_cost = m * tot_v
    if cap_cost <= _CAP and cap_cost <= val_cost:
        return dp_capacity(items, W)
    if val_cost <= _CAP:
        return dp_value(items, tot_v, W)
    if m <= 30:
        return mitm(items, W)
    # No bound met (the rules say this never happens): fall back to the
    # Pareto frontier, exact and free of any giant allocation.
    return pareto(items, W)

import os
import sys


def solve_cases(nums):
    it = iter(nums)
    t = next(it)
    out = []
    for _ in range(t):
        n = next(it)
        W = next(it)
        out.append(str(solve_one(n, W, it)))
    return out


def main(argv):
    if len(argv) >= 3:
        # Local testing: python3 main.py <infile> <outfile>
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
        in_path = os.path.join(in_dir, names[0])
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", names[0][:-3] + ".out")
    with open(in_path, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    lines = solve_cases(nums)
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv)
