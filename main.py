"""Exact 0/1 knapsack solver for the make.fun Knapsack Blitz bounty.

Reads one batch file from /input/<id>.in and writes one answer per case to
/output/<id>.out.  Standard library only, no network.

For each case the solver picks, per case, the cheapest exact method among
the four regimes the brief guarantees:

  * every usable item fits            -> their total value
  * n * W small                        -> DP over capacities
  * n * total usable value small       -> DP over values
  * n <= 30                            -> meet in the middle
  * anything else (should not occur)   -> dominance-pruned Pareto frontier

Usable means weight <= W.  Items of value 0 never help an optimum and are
dropped up front.
"""

import os
import sys
from bisect import bisect_right

# A DP is only ever run when its cell count fits this bound, so the tables
# stay small and fast on the grader's 1-CPU sandbox.
CELL_LIMIT = 2_000_000


def solve_capacity(items, W):
    """DP over capacities: dp[c] = best value with total weight exactly <= c.

    items are (weight, value) with 0 < weight <= W and value > 0.
    """
    dp = [0] * (W + 1)
    limit = 0  # greatest total weight reachable with the items seen so far
    for w, v in items:
        hi = limit + w
        if hi > W:
            hi = W
        shifted = [x + v for x in dp[:hi + 1 - w]]
        seg = dp[w:hi + 1]
        dp[w:hi + 1] = [a if a >= b else b for a, b in zip(seg, shifted)]
        limit = hi
    # dp is only filled up to the greatest reachable weight, so the optimum
    # is the table's maximum, not necessarily dp[W] itself.
    return max(dp)


def solve_value(items, W, total_v):
    """DP over values: dp[v] = least weight achieving total value v.

    items are (weight, value) with 0 < weight <= W and value > 0.
    """
    INF = 1 << 62
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    reached = 0  # greatest total value reachable with the items seen so far
    for w, v in items:
        hi = reached + v
        shifted = [x + w for x in dp[:hi + 1 - v]]
        seg = dp[v:hi + 1]
        dp[v:hi + 1] = [a if a <= b else b for a, b in zip(seg, shifted)]
        reached = hi
    for value in range(total_v, -1, -1):
        if dp[value] <= W:
            return value
    return 0


def _subsets_capped(part, W):
    """All (weight, value) subset sums of part, dropping any partial sum
    already heavier than W (adding more items can only grow the weight)."""
    res = [(0, 0)]
    for w, v in part:
        res = res + [(a + w, b + v) for a, b in res if a + w <= W]
    return res


def solve_mitm(items, W):
    """Meet in the middle for n <= 30: enumerate both halves, keep the
    left half's Pareto frontier, and binary-search it for each right half
    subset."""
    n = len(items)
    half = n // 2
    left = _subsets_capped(items[:half], W)
    left.sort()
    lw = []
    lv = []
    best = -1
    for w, v in left:
        if v > best:
            lw.append(w)
            lv.append(v)
            best = v
    ans = 0
    for w, v in _subsets_capped(items[half:], W):
        i = bisect_right(lw, W - w) - 1
        if i >= 0:
            tot = v + lv[i]
            if tot > ans:
                ans = tot
    return ans


def solve_frontier(items, W):
    """Exact fallback: maintain the Pareto frontier of (weight, value)
    pairs, dropping every pair another pair beats on both coordinates."""
    frontier = [(0, 0)]
    for w, v in items:
        cand = frontier + [(a + w, b + v) for a, b in frontier
                           if a + w <= W]
        cand.sort()
        pruned = []
        best = -1
        for a, b in cand:
            if b > best:
                pruned.append((a, b))
                best = b
        frontier = pruned
    return frontier[-1][1] if frontier else 0


def solve_case(items, W):
    """items are raw (weight, value) pairs; returns the exact optimum."""
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable or W == 0:
        return 0
    n = len(usable)
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    cost_cap = n * W
    cost_val = n * total_v
    cap_ok = cost_cap <= CELL_LIMIT
    val_ok = cost_val <= CELL_LIMIT
    if n <= 30:
        # Meet in the middle costs about 2**(n/2) subset enumerations;
        # use it when it beats both DPs, or when neither DP applies.
        mitm_cost = 1 << (n // 2 + 1)
        dp_cost = min(cost_cap, cost_val) if (cap_ok or val_ok) else 1 << 62
        if mitm_cost * 4 < dp_cost or (not cap_ok and not val_ok):
            return solve_mitm(usable, W)
    if cap_ok and (not val_ok or cost_cap <= cost_val):
        return solve_capacity(usable, W)
    if val_ok:
        return solve_value(usable, W, total_v)
    return solve_frontier(usable, W)


def main(argv):
    if len(argv) >= 3:
        # Local testing override: main.py <input.in> <output.out>
        in_path = argv[1]
        out_path = argv[2]
    else:
        in_dir = "/input"
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        in_path = os.path.join(in_dir, names[0])
        out_dir = "/output"
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, names[0][:-3] + ".out")
    data = list(map(int, open(in_path, "rb").read().split()))
    pos = 0
    t = data[0]
    pos = 1
    answers = []
    for _ in range(t):
        n = data[pos]
        W = data[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((data[pos], data[pos + 1]))
            pos += 2
        answers.append(str(solve_case(items, W)))
    with open(out_path, "w") as f:
        f.write("\n".join(answers))
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv)
