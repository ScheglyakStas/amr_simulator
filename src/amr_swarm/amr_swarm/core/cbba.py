"""Consensus-Based Bundle Algorithm (Choi, Brunet & How, "Consensus-based decentralized auctions for robust task
allocation", IEEE T-RO 2009) for one agent (pure Python).

Every agent keeps, for every task j, the winning bid ``y[j]`` and the winner ``z[j]`` as far as it knows, plus for
every agent m the time ``s[m]`` of its newest information from m. It builds a **bundle** of at most ``limit`` tasks
greedily by marginal gain (score of its path with the task inserted at the best position minus without), bidding
only where it beats the current winner. Agents exchange (y, z, s) with their neighbours and apply the CBBA decision
table (update / reset / leave per task). An agent outbid on a task drops it and every task added after it (their
bids assumed the dropped one), then rebuilds. With a score that has diminishing marginal gain, all agents converge to
the same conflict-free assignment within a bounded number of exchange rounds on a connected network.

Ties: equal bids go to the agent with the lower rank (robot index). Tasks disappear when they are executed (picked
up); ``set_tasks`` removes them everywhere.
"""

from __future__ import annotations

from typing import Callable

EPS = 1e-9
Score = Callable[[list[str]], "float | None"]  # score of an ordered task path (None = infeasible)


class CBBA:
    def __init__(self, me: str, agents: list[str], limit: int = 2):
        self.me = me
        self.rank = {a: i for i, a in enumerate(agents)}
        self.limit = limit
        self.y: dict[str, float] = {}
        self.z: dict[str, str] = {}
        self.s: dict[str, float] = {}
        self.bundle: list[str] = []   # in the order the tasks were added
        self.path: list[str] = []     # in execution order
        self.tasks: set[str] = set()

    # ---- helpers
    def beats(self, y1: float, a1: str, y2: float, a2: str) -> bool:
        """Does bid (y1 by a1) beat bid (y2 by a2)?"""
        if not a2:
            return y1 > EPS
        if y1 > y2 + EPS:
            return True
        if abs(y1 - y2) <= EPS:
            return self.rank.get(a1, 1 << 30) < self.rank.get(a2, 1 << 30)
        return False

    def winner(self, j: str) -> str:
        return self.z.get(j, "")

    def set_tasks(self, tasks) -> bool:
        """The current task set (new ones added unassigned, vanished ones removed everywhere). True if this agent's
        bundle changed."""
        tasks = set(tasks)
        gone = self.tasks - tasks
        self.tasks = tasks
        for j in gone:
            self.y.pop(j, None)
            self.z.pop(j, None)
        changed = any(j in gone for j in self.bundle)
        self.bundle = [j for j in self.bundle if j in tasks]
        self.path = [j for j in self.path if j in tasks]
        return changed

    def release_all(self) -> None:
        """Give up every bid (e.g. the battery no longer covers them)."""
        for j in self.bundle:
            if self.z.get(j) == self.me:
                self.y[j], self.z[j] = 0.0, ""
        self.bundle, self.path = [], []

    # ---- bundle construction
    def build_bundle(self, score: Score) -> bool:
        """Add tasks while the bundle has room and some task can be won. True if the bundle changed."""
        changed = False
        while len(self.bundle) < self.limit:
            base = score(self.path) if self.path else 0.0
            if base is None:  # the current path became infeasible (battery): start over
                self.release_all()
                return True
            best = None
            for j in sorted(self.tasks - set(self.bundle)):
                for n in range(len(self.path) + 1):
                    sc = score(self.path[:n] + [j] + self.path[n:])
                    if sc is None:
                        continue
                    gain = sc - base
                    if gain <= EPS:
                        continue
                    if not self.beats(gain, self.me, self.y.get(j, 0.0), self.z.get(j, "") if self.z.get(j) !=
                                      self.me else ""):
                        continue
                    if best is None or gain > best[0] + EPS:
                        best = (gain, j, n)
            if best is None:
                break
            gain, j, n = best
            self.bundle.append(j)
            self.path.insert(n, j)
            self.y[j], self.z[j] = gain, self.me
            changed = True
        return changed

    # ---- consensus
    def message(self, t: float) -> tuple[dict, dict, dict]:
        s = dict(self.s)
        s[self.me] = t
        return dict(self.y), dict(self.z), s

    def receive(self, k: str, yk: dict[str, float], zk: dict[str, str], sk: dict[str, float], t: float) -> bool:
        """Apply sender ``k``'s view (CBBA decision table). True if this agent's bundle lost tasks."""
        i = self.me
        si = self.s
        for j in self.tasks:
            ykj, zkj = yk.get(j, 0.0), zk.get(j, "")
            yij, zij = self.y.get(j, 0.0), self.z.get(j, "")

            def newer(m: str) -> bool:  # does k have newer information about m than i?
                return sk.get(m, -1.0) > si.get(m, -1.0)

            act = "leave"
            if zkj == k:
                if zij == i:
                    act = "update" if self.beats(ykj, zkj, yij, zij) else "leave"
                elif zij == k:
                    act = "update"
                elif zij == "":
                    act = "update"
                else:  # zij = m
                    act = "update" if newer(zij) or self.beats(ykj, zkj, yij, zij) else "leave"
            elif zkj == i:
                if zij == i:
                    act = "leave"
                elif zij == k:
                    act = "reset"
                elif zij == "":
                    act = "leave"
                else:
                    act = "reset" if newer(zij) else "leave"
            elif zkj != "":  # zkj = m, not i or k
                m = zkj
                if zij == i:
                    act = "update" if newer(m) and self.beats(ykj, zkj, yij, zij) else "leave"
                elif zij == k:
                    act = "update" if newer(m) else "reset"
                elif zij == m:
                    act = "update" if newer(m) else "leave"
                elif zij == "":
                    act = "update" if newer(m) else "leave"
                else:  # zij = n, not i, k or m
                    n = zij
                    if newer(m) and newer(n):
                        act = "update"
                    elif newer(m) and self.beats(ykj, zkj, yij, zij):
                        act = "update"
                    elif newer(n) and not newer(m) and si.get(m, -1.0) > sk.get(m, -1.0):
                        act = "reset"
            else:  # zkj = none
                if zij == i:
                    act = "leave"
                elif zij == k:
                    act = "update"
                elif zij == "":
                    act = "leave"
                else:
                    act = "update" if newer(zij) else "leave"
            if act == "update":
                self.y[j], self.z[j] = ykj, zkj
            elif act == "reset":
                self.y[j], self.z[j] = 0.0, ""
        # timestamps: direct contact with k now, relayed information about the others
        si[k] = t
        for m, tm in sk.items():
            if m != i and m != k and tm > si.get(m, -1.0):
                si[m] = tm
        return self._release_outbid()

    def _release_outbid(self) -> bool:
        for n, j in enumerate(self.bundle):
            if self.z.get(j) != self.me:
                for later in self.bundle[n + 1:]:
                    if self.z.get(later) == self.me:
                        self.y[later], self.z[later] = 0.0, ""
                dropped = set(self.bundle[n:])
                self.bundle = self.bundle[:n]
                self.path = [p for p in self.path if p not in dropped]
                return True
        return False

    def drop(self, j: str) -> None:
        """Remove task ``j`` from this agent's bundle (it is executed, or the agent cannot do it after all)."""
        if j in self.bundle:
            n = self.bundle.index(j)
            for later in self.bundle[n:]:
                if self.z.get(later) == self.me:
                    self.y[later], self.z[later] = 0.0, ""
            dropped = set(self.bundle[n:])
            self.bundle = self.bundle[:n]
            self.path = [p for p in self.path if p not in dropped]

    def assignment(self) -> dict[str, str]:
        return {j: self.z.get(j, "") for j in self.tasks}
