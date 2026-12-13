"""Python version of mapping_score.awk and planning_score.awk (no gawk needed).

usage: python3 score.py planning.out mapping.map planning.path
"""
import sys

ROWS, COLS = 21, 49


def map_score(reference, rows):
    """10 per equal symbol, -5 per wrong one; best shift, 0.85 per cell of shift."""
    best, shift = -200000, 0
    for di in range(-2, 3):
        for dj in range(-2, 3):
            total = 0
            for line, row in enumerate(rows, 1):
                ref = reference[line + di - 1] if 1 <= line + di <= len(reference) else ""
                if len(ref) != COLS:
                    continue
                for i in range(1, COLS + 1):
                    if 1 <= i + dj <= len(row) and row[i + dj - 1] != " ":
                        total += 10 if ref[i - 1] == row[i + dj - 1] else -5
            if total > best:
                best, shift = total, abs(di) + abs(dj)
    return best * 0.85 ** shift


def path_score(lines, path_lines):
    """(score, message) for a .path file; 1.0 is the best."""
    def symbol(x, y):      # x, y in half cells from the start
        row, col = ROWS // 2 - y, COLS // 2 + x
        line = lines[row] if 0 <= row < ROWS else ""
        return line[col] if 0 <= col < len(line) else " "

    targets = {int(t) for t in lines[ROWS].split()}
    best = float(lines[ROWS + 1].split()[0])
    points = [tuple(int(v) for v in l.split()[:2]) for l in path_lines if l.strip()]
    if not points or points[0] != (0, 0) or points[-1] != (0, 0):
        return 0.0, "the path must start and end at 0 0"
    visited, length = {0}, 0.0
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        if symbol(ax + bx, ay + by) not in "-|":
            return 0.0, "no line between %s and %s" % ((ax, ay), (bx, by))
        if symbol(2 * bx, 2 * by).isdigit():
            visited.add(int(symbol(2 * bx, 2 * by)))
        length += abs(bx - ax) + abs(by - ay)
    missing = sorted(targets - visited)
    top = 1 - len(missing) / len(targets)
    score = min(best / length - len(missing) / len(targets), top) if length else 0.0
    return score, "targets not visited: %s" % missing if missing else "all targets visited"


if __name__ == "__main__":
    reference, map_file, path_file = (open(f).read().split("\n") for f in sys.argv[1:4])
    grid = reference[:ROWS]
    print("Mapping score: %.1f of %.1f" % (map_score(grid, map_file[:ROWS]), map_score(grid, grid)))
    print("Planning score: %.3f of 1.0 (%s)" % path_score(reference, path_file))
