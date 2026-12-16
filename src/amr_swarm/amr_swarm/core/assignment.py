"""Optimal assignment (Hungarian method, Kuhn-Munkres with potentials, O(n^2 m)) (pure Python).

Used by the central planner (``--algo cbs``) to give each free robot at most one order.
"""

from __future__ import annotations

import math

FORBIDDEN = math.inf


def hungarian(cost: list[list[float]]) -> list[int]:
    """Minimum-cost assignment of rows to columns: ``result[i]`` = column of row i, or -1.

    Rectangular matrices are fine (the smaller side is fully assigned when possible). Entries equal to
    ``FORBIDDEN`` (inf) are never used: a row whose only options are forbidden stays unassigned.
    """
    n = len(cost)
    m = len(cost[0]) if n else 0
    if n == 0 or m == 0:
        return [-1] * n
    finite = [c for row in cost for c in row if c != FORBIDDEN]
    big = (max(finite) - min(finite) + 1.0) * (n + m) + 1.0 if finite else 1.0
    if n > m:  # solve the transpose so that rows <= columns
        t = hungarian([[cost[i][j] for i in range(n)] for j in range(m)])
        out = [-1] * n
        for j, i in enumerate(t):
            if i >= 0:
                out[i] = j
        return out
    a = [[big if c == FORBIDDEN else c for c in row] for row in cost]
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)      # p[j]: row assigned to column j (1-based, 0 = none)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], math.inf, 0
            row = a[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = [-1] * n
    for j in range(1, m + 1):
        if p[j] and cost[p[j] - 1][j - 1] != FORBIDDEN:
            out[p[j] - 1] = j - 1
    return out
