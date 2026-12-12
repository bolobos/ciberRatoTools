"""Offline test of localization.py (no Webots needed).

A 14 x 7 node line maze, a differential-drive robot with wheel slip, radius
and axle errors, a compass quantised to 0.1 and 3 ground sensors. The robot
drives a full exploration tour using ONLY the estimated pose (closed loop,
like the real agent), and we compare the estimate with the true pose.

    python3 tools/sim_localization.py            # one run, prints a summary
    python3 tools/sim_localization.py --runs 20  # many random mazes
    python3 tools/sim_localization.py --plot out.png
"""

import argparse
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import localization as L  # noqa: E402

CELL = L.CELL
DT = 0.016
COLS, ROWS = 14, 7


def make_maze(rng):
    """Random spanning tree over the nodes + a few extra links (loops)."""
    nodes = [(i, j) for i in range(COLS) for j in range(ROWS)]
    start = (rng.randrange(COLS), rng.randrange(ROWS))
    seen, stack, edges = {start}, [start], set()
    while stack:
        n = stack[-1]
        nb = [(n[0] + d[0], n[1] + d[1]) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        nb = [m for m in nb if 0 <= m[0] < COLS and 0 <= m[1] < ROWS and m not in seen]
        if not nb:
            stack.pop()
            continue
        m = rng.choice(nb)
        seen.add(m)
        edges.add(tuple(sorted((n, m))))
        stack.append(m)
    for _ in range(12):
        a = rng.choice(nodes)
        d = rng.choice(((1, 0), (0, 1)))
        b = (a[0] + d[0], a[1] + d[1])
        if b[0] < COLS and b[1] < ROWS:
            edges.add(tuple(sorted((a, b))))
    return start, edges


def tour(start, edges):
    """DFS walk that drives every reachable edge (node list)."""
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen, walk = {start}, [start]

    def dfs(n):
        for m in adj[n]:
            if m not in seen:
                seen.add(m)
                walk.append(m)
                dfs(m)
                walk.append(n)
    dfs(start)
    return walk


def dist_to_maze(px, py, edges):
    best = 1e9
    for a, b in edges:
        ax, ay, bx, by = a[0] * CELL, a[1] * CELL, b[0] * CELL, b[1] * CELL
        if ay == by:
            dx = max(min(ax, bx) - px, 0, px - max(ax, bx))
            d = math.hypot(dx, py - ay)
        else:
            dy = max(min(ay, by) - py, 0, py - max(ay, by))
            d = math.hypot(px - ax, dy)
        best = min(best, d)
    return best


class World:
    def __init__(self, rng, edges, start, noise):
        self.rng = rng
        self.edges = edges
        self.noise = noise
        self.R = L.WHEEL_RADIUS * (1 + rng.gauss(0, noise["radius"]))
        self.B = L.AXLE_LENGTH * (1 + rng.gauss(0, noise["axle"]))
        self.x, self.y = start[0] * CELL, start[1] * CELL
        self.th = rng.choice((0.0, math.pi / 2, math.pi, -math.pi / 2))
        self.el = self.er = 0.0

    def move(self, wl, wr):
        n = self.noise
        rl = wl * DT * (1 + self.rng.gauss(0, n["motor"]))
        rr = wr * DT * (1 + self.rng.gauss(0, n["motor"]))
        self.el += rl
        self.er += rr
        dl = rl * self.R * (1 + self.rng.gauss(0, n["slip"]))
        dr = rr * self.R * (1 + self.rng.gauss(0, n["slip"]))
        ds, dth = 0.5 * (dl + dr), (dr - dl) / self.B
        m = self.th + 0.5 * dth
        self.x += ds * math.cos(m)
        self.y += ds * math.sin(m)
        self.th = L.wrap(self.th + dth)

    def encoders(self):
        q = 0.00628
        return round(self.el / q) * q, round(self.er / q) * q

    def compass(self):
        c0 = math.sin(self.th) + self.rng.gauss(0, self.noise["compass"])
        c1 = math.cos(self.th) + self.rng.gauss(0, self.noise["compass"])
        return L.compass_heading((round(c0 * 10) / 10, round(c1 * 10) / 10))

    def ground(self):
        out = []
        for a, b in L.GROUND_POS:
            px = self.x + a * math.cos(self.th) - b * math.sin(self.th)
            py = self.y + a * math.sin(self.th) + b * math.cos(self.th)
            dark = dist_to_maze(px, py, self.edges) < L.LINE_HALF
            out.append(300 + self.rng.gauss(0, 20) if dark else 900 + self.rng.gauss(0, 20))
        return out


def run(seed, noise, plot=None, verbose=True):
    rng = random.Random(seed)
    start, edges = make_maze(rng)
    walk = tour(start, edges)
    w = World(rng, edges, start, noise)
    ekf = L.EKFLocalizer()
    ekf.reset(w.compass(), *w.encoders())
    ox, oy = start[0] * CELL, start[1] * CELL     # estimate frame offset

    speed, look, spin_mode = 0.10, 0.045, None
    i, t = 1, 0.0
    errs, odo_errs, odoc_errs, off_line, ts = [], [], [], 0.0, []
    while i < len(walk) and t < 1500:
        x, y, th = ekf.s
        x += ox
        y += oy
        gx, gy = walk[i][0] * CELL, walk[i][1] * CELL
        dist = math.hypot(gx - x, gy - y)
        want = math.atan2(gy - y, gx - x)
        alpha = L.wrap(want - th)
        if spin_mode is None and abs(alpha) > 1.2:
            spin_mode = want
        if spin_mode is not None:
            e = L.wrap(spin_mode - th)
            if abs(e) < 0.04:
                spin_mode = None
                wl = wr = 0.0
            else:
                s = max(0.8, min(5.0, 6 * abs(e))) * (1 if e > 0 else -1)
                wl, wr = -s, s
        else:
            if dist < 0.01 or (dist < 0.03 and abs(alpha) > math.pi / 2):
                i += 1
                continue
            # pure pursuit towards a point on the segment prev -> goal
            px, py = walk[i - 1][0] * CELL, walk[i - 1][1] * CELL
            sx, sy = gx - px, gy - py
            u = max(0.0, min(1.0, ((x - px) * sx + (y - py) * sy) / (CELL * CELL)))
            u = min(1.0, u + look / CELL)
            tx, ty = px + sx * u, py + sy * u
            a2 = L.wrap(math.atan2(ty - y, tx - x) - th)
            d2 = max(math.hypot(tx - x, ty - y), 1e-3)
            v = min(speed, 1.5 * dist + 0.02)
            om = v * 2 * math.sin(a2) / d2
            wl = (v - om * L.AXLE_LENGTH / 2) / L.WHEEL_RADIUS
            wr = (v + om * L.AXLE_LENGTH / 2) / L.WHEEL_RADIUS
            sc = max(1, abs(wl) / 6.27, abs(wr) / 6.27)
            wl, wr = wl / sc, wr / sc
        w.move(wl, wr)
        t += DT
        ekf.step(*w.encoders(), w.compass(), w.ground())
        tx_, ty_ = w.x - ox, w.y - oy
        errs.append(math.hypot(ekf.s[0] - tx_, ekf.s[1] - ty_))
        odo_errs.append(math.hypot(ekf.odo[0] - tx_, ekf.odo[1] - ty_))
        odoc_errs.append(math.hypot(ekf.odo_c[0] - tx_, ekf.odo_c[1] - ty_))
        ts.append(t)
        off_line = max(off_line, dist_to_maze(w.x, w.y, edges))

    done = i >= len(walk)
    res = {
        "seed": seed, "done": done, "time": t, "nodes": len(walk),
        "mean": 1000 * sum(errs) / len(errs), "max": 1000 * max(errs),
        "final": 1000 * errs[-1], "odo_final": 1000 * odo_errs[-1],
        "odoc_final": 1000 * odoc_errs[-1], "off_line": 1000 * off_line,
        "line": ekf.n_line, "cross": ekf.n_cross, "end": ekf.n_end, "rej": ekf.n_rejected,
    }
    if verbose:
        print("seed %(seed)d: tour %(nodes)d nodes, %(time).0f s, finished=%(done)s\n"
              "  EKF error  mean %(mean).1f mm  max %(max).1f mm  final %(final).1f mm\n"
              "  final error odometry only %(odo_final).0f mm, odometry+compass "
              "%(odoc_final).0f mm\n"
              "  true robot max distance from a line %(off_line).1f mm\n"
              "  updates: %(line)d line, %(cross)d crossing, %(end)d line end, %(rej)d rejected" % res)
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.plot(ts, [1000 * e for e in odo_errs], label="encoders only", color="#c44e52")
        ax.plot(ts, [1000 * e for e in odoc_errs], label="encoders + compass", color="#dd8452")
        ax.plot(ts, [1000 * e for e in errs], label="EKF (encoders + compass + ground)",
                color="#4c72b0", lw=2)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("position error (mm)")
        ax.set_yscale("log")
        ax.grid(alpha=.3)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)
        ax.set_title("Localization error, offline simulation")
        fig.tight_layout()
        fig.savefig(plot, dpi=150)
        print("plot saved to", plot)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--noise", type=float, default=1.0, help="noise multiplier")
    ap.add_argument("--plot")
    a = ap.parse_args()
    k = a.noise
    noise = {"radius": 0.01 * k, "axle": 0.02 * k, "motor": 0.03 * k,
             "slip": 0.02 * k, "compass": 0.02 * k}
    results = [run(a.seed + n, noise, plot=a.plot if n == 0 else None,
                   verbose=a.runs == 1) for n in range(a.runs)]
    if a.runs > 1:
        for r in results:
            print("seed %3d done=%d mean %5.1f max %6.1f final %5.1f | odo %6.0f "
                  "odo+c %5.0f | off-line %5.1f mm" % (
                      r["seed"], r["done"], r["mean"], r["max"], r["final"],
                      r["odo_final"], r["odoc_final"], r["off_line"]))
        print("all finished: %s, worst max error %.1f mm, worst off-line %.1f mm" % (
            all(r["done"] for r in results), max(r["max"] for r in results),
            max(r["off_line"] for r in results)))
