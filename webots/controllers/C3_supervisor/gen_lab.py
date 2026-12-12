#!/usr/bin/env python3
"""Generate random C3/C4 test labs in the same format as C3a-lab.xml.

The lab is a grid of 13 x 6 nodes ('+'). Neighbouring nodes are joined by
ground lines ('--' horizontally, '|' vertically). Targets sit on nodes, and
Target 0 is where the robot starts (the supervisor puts the robot there).

The C3_supervisor always loads C3-lab.xml from this folder, for both
rmi_challenge_3.wbt and rmi_challenge_4.wbt. Use --install to write the new lab
there (the first time, the original is saved as C3-lab.orig.xml).

Examples:
  python3 gen_lab.py --targets 5                 # print a lab
  python3 gen_lab.py --targets 7 --seed 42 -o labs/lab_s42_t7.xml
  python3 gen_lab.py --targets 3 --install       # use it in Webots
  python3 gen_lab.py --batch 20 --outdir labs    # 20 labs, 1..7 targets
  python3 gen_lab.py --check C3a-lab.xml         # parse and check a lab
  python3 gen_lab.py --use labs/lab_t3_a.xml     # load a saved lab
  python3 gen_lab.py --restore                   # put the original back
"""
import argparse
import os
import random
import re
import shutil
import sys
from collections import deque

NX, NY = 13, 6            # nodes across, nodes up
WIDTH, HEIGHT = 28, 14    # lab size in the XML
HERE = os.path.dirname(os.path.abspath(__file__))


def node_xy(i, j):
    """Lab coordinates of node (i, j): X = 2 + 2i, Y = 2 + 2j."""
    return 2 + 2 * i, 2 + 2 * j


def neighbours(i, j):
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a, b = i + di, j + dj
        if 0 <= a < NX and 0 <= b < NY:
            yield a, b


def edge(a, b):
    return (a, b) if a < b else (b, a)


def make_maze(rng, coverage, loops):
    """Random spanning tree over part of the grid, plus a few extra edges.

    coverage: share of the nodes that are reachable (the rest has no lines).
    loops: share of the remaining possible edges added back, to make cycles.
    """
    start = (rng.randrange(NX), rng.randrange(NY))
    want = max(2, int(round(coverage * NX * NY)))
    visited = {start}
    edges = set()
    stack = [start]
    # Depth-first growth gives long corridors, like the course labs.
    while stack and len(visited) < want:
        cur = stack[-1]
        free = [n for n in neighbours(*cur) if n not in visited]
        if not free:
            stack.pop()
            continue
        nxt = rng.choice(free)
        visited.add(nxt)
        edges.add(edge(cur, nxt))
        stack.append(nxt)
    extra = [edge(a, b) for a in visited for b in neighbours(*a)
             if b in visited and edge(a, b) not in edges]
    extra = sorted(set(extra))
    rng.shuffle(extra)
    edges.update(extra[:int(round(loops * len(extra)))])
    return visited, edges


def render_rows(edges):
    """Turn the edge set into the 13 <Row> patterns (Pos 12 .. 0)."""
    w = 3 * (NX - 1) + 5          # 41 characters, as in the course files
    rows = {}
    for pos in range(13):
        rows[pos] = [" "] * w
    for j in range(NY):
        pos = 2 * j + 1
        for i in range(NX):
            c = 2 + 3 * i
            rows[pos][c] = "+"
            if edge((i, j), (i + 1, j)) in edges:
                rows[pos][c + 1] = rows[pos][c + 2] = "-"
            if edge((i, j), (i, j + 1)) in edges:
                rows[pos + 1][c] = "|"
    return [(pos, "".join(rows[pos])) for pos in range(12, -1, -1)]


def to_xml(name, targets, edges):
    out = ['<Lab Name="%s" Height="%d" Width="%d">' % (name, HEIGHT, WIDTH)]
    for (i, j) in targets:
        x, y = node_xy(i, j)
        out.append('\t\t<Beacon X="%d" Y="%d.0" Height="4.0"/>' % (x, y))
        out.append('\t\t<Target X="%d" Y="%d.0" Radius="1.0"/>' % (x, y))
    for pos, pat in render_rows(edges):
        out.append('\t\t<Row  Pos="%s"%s Height="0.0" Pattern="%s"  />'
                   % (pos, " " if pos < 10 else "", pat))
    out.append("</Lab>")
    return "\n".join(out) + "\n"


def parse(path):
    """Read a lab file back into (targets, nodes with lines, edges)."""
    text = open(path).read()
    targets = []
    for x, y in re.findall(r'<Target\s+X="([\d.]+)"\s+Y="([\d.]+)"', text):
        targets.append(((int(float(x)) - 2) // 2, (int(float(y)) - 2) // 2))
    rows = {int(p): pat for p, pat in
            re.findall(r'<Row\s+Pos="(\d+)"[^>]*Pattern="([^"]*)"', text)}
    edges = set()
    for j in range(NY):
        hp, vp = rows.get(2 * j + 1, ""), rows.get(2 * j + 2, "")
        for i in range(NX):
            c = 2 + 3 * i
            if i + 1 < NX and hp[c + 1:c + 3] == "--":
                edges.add(edge((i, j), (i + 1, j)))
            if j + 1 < NY and len(vp) > c and vp[c] == "|":
                edges.add(edge((i, j), (i, j + 1)))
    return targets, edges


def reachable(start, edges):
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen, q = {start}, deque([start])
    while q:
        for n in adj.get(q.popleft(), []):
            if n not in seen:
                seen.add(n)
                q.append(n)
    return seen


def check(path):
    targets, edges = parse(path)
    print("%s: %d targets, %d line segments" % (path, len(targets), len(edges)))
    if not targets:
        print("  no targets: the supervisor needs at least Target 0 (start)")
        return False
    seen = reachable(targets[0], edges)
    ok = True
    for k, t in enumerate(targets):
        x, y = node_xy(*t)
        state = "start" if k == 0 else ("reachable" if t in seen else "NOT REACHABLE")
        ok &= t in seen
        print("  target %d at X=%d Y=%d: %s" % (k, x, y, state))
    if len(set(targets)) != len(targets):
        print("  two targets share a node")
        ok = False
    return ok


def generate(seed, n_targets, coverage, loops, name=None):
    rng = random.Random(seed)
    nodes, edges = make_maze(rng, coverage, loops)
    targets = rng.sample(sorted(nodes), n_targets)
    name = name or "RMI gen s%d t%d" % (seed, n_targets)
    return to_xml(name, targets, edges)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--targets", "-t", type=int, default=3,
                   help="number of targets, 1-7, including the start (default 3)")
    p.add_argument("--seed", "-s", type=int, help="random seed (default: random)")
    p.add_argument("--coverage", type=float, default=0.85,
                   help="share of the nodes that have lines (default 0.85)")
    p.add_argument("--loops", type=float, default=0.15,
                   help="share of extra edges that make cycles (default 0.15)")
    p.add_argument("-o", "--output", help="write to this file")
    p.add_argument("--install", action="store_true",
                   help="write to C3-lab.xml so Webots uses it")
    p.add_argument("--batch", type=int, help="write this many labs to --outdir")
    p.add_argument("--outdir", default="labs")
    p.add_argument("--check", metavar="FILE", help="check an existing lab file")
    p.add_argument("--use", metavar="FILE",
                   help="copy a saved lab (e.g. labs/lab_t3_a.xml) to C3-lab.xml")
    p.add_argument("--restore", action="store_true",
                   help="put the original C3-lab.xml back")
    a = p.parse_args()

    lab = os.path.join(HERE, "C3-lab.xml")
    backup = os.path.join(HERE, "C3-lab.orig.xml")

    if a.check:
        sys.exit(0 if check(a.check) else 1)
    if a.use:
        if not check(a.use):
            sys.exit("not using %s: it failed the check" % a.use)
        if not os.path.exists(backup):
            shutil.copy(lab, backup)
            print("saved the original lab as C3-lab.orig.xml")
        shutil.copy(a.use, lab)
        print("C3-lab.xml is now %s; reload the world in Webots" % a.use)
        return
    if a.restore:
        if not os.path.exists(backup):
            sys.exit("no C3-lab.orig.xml to restore")
        shutil.copy(backup, lab)
        print("restored C3-lab.xml from C3-lab.orig.xml")
        return
    if not 1 <= a.targets <= 7:
        sys.exit("--targets must be between 1 and 7")

    if a.batch:
        os.makedirs(a.outdir, exist_ok=True)
        base = a.seed if a.seed is not None else random.randrange(10 ** 6)
        for k in range(a.batch):
            seed, nt = base + k, 1 + k % 7
            path = os.path.join(a.outdir, "lab_s%d_t%d.xml" % (seed, nt))
            with open(path, "w") as f:
                f.write(generate(seed, nt, a.coverage, a.loops))
            print(path)
        return

    seed = a.seed if a.seed is not None else random.randrange(10 ** 6)
    xml = generate(seed, a.targets, a.coverage, a.loops)
    if a.install:
        if not os.path.exists(backup):
            shutil.copy(lab, backup)
            print("saved the original lab as C3-lab.orig.xml")
        with open(lab, "w") as f:
            f.write(xml)
        print("wrote C3-lab.xml (seed %d, %d targets); reload the world in Webots"
              % (seed, a.targets))
    elif a.output:
        os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
        with open(a.output, "w") as f:
            f.write(xml)
        print("wrote %s (seed %d)" % (a.output, seed))
    else:
        sys.stdout.write(xml)


if __name__ == "__main__":
    main()
