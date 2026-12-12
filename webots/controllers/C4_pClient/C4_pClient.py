"""sample2 controller."""

# You may need to import some classes of the controller module. Ex:
#  from controller import Robot, Motor, DistanceSensor
from controller import Robot

# create the Robot instance.
robot = Robot()

# get the time step of the current world.
timestep = int(robot.getBasicTimeStep())

# You should insert a getDevice-like function in order to get the
# instance of a device of the robot. Something like:
#  motor = robot.getDevice('motorname')
# C4: NO GPS. The pose comes from localization.py (encoders + compass +
# ground sensors). GPS is only read inside localization.py when its debug
# flag DEBUG_GPS is True, to measure the error while developing.
from localization import WebotsLocalizer
loc = WebotsLocalizer(robot, timestep)

camera = robot.getDevice('camera')
camera.enable(timestep)

# (added) the compass is needed for the robot heading
compass = robot.getDevice('compass')
compass.enable(timestep)


# ==========================================================================
# ADDED: map the maze, find the targets, plan and drive the shortest closed path
#
# C4 controller (built on our C3 controller): map the line maze, find the targets, plan the shortest
# closed path through all of them and drive it.
#
# Phases
#   1. MAPPING  - explore the whole maze (same method as C2) and, at the same
#                 time, spot the coloured target squares with the camera.
#   2. PLANNING - BFS distances between every pair of targets over the map we
#                 built, then try every visiting order (targets <= 7, so brute
#                 force is exact) to get the shortest closed path
#                 start(target 0) -> all targets -> start.
#                 Writes planning.path (the path) and mapping.map (the map).
#   3. RUN      - drive back to the start, then drive the planned tour if there
#                 is enough time left, and stop on the start node.
#
# Mapping details (same as the C2 explorer):
#
# The robot only uses its own sensors:
#   * localization.py gives the pose (x, y, theta) WITHOUT GPS: wheel
#     odometry fused with the compass and the ground sensors in an EKF.
#     The start node is the origin, so maze nodes sit on multiples of CELL.
#   * The camera (tilted towards the floor) is projected onto the ground to
#     check, for every nearby segment of the grid, whether a black line is
#     drawn there. Each frame adds a vote for "line" or "no line".
#   * The ground sensors confirm the segment currently being driven on.
#
# Exploration: always head for the closest node that still has a segment
# we have not seen, using only segments we know exist. On straight segments
# the ground sensors keep the robot on the line (pure pursuit on the estimated
# pose near the nodes), and it stops and turns on the spot at every corner.
# When nothing is left to explore (or time runs short) mapping ends and the
# planning phase starts.
# ==========================================================================


import heapq
import itertools
import math
import os


# --- Geometry of the maze and of the e-puck -------------------------------
CELL = 0.15                 # distance between maze nodes (m)
GPS_OFFSET = 0.0095         # the GPS sits 9.5 mm behind the robot centre
WHEEL_RADIUS = 0.0200
AXLE_LENGTH = 0.052
MAX_WHEEL_SPEED = 6.27

CAM_X = 0.03                # camera position in the robot frame (m)
CAM_Z = 0.028
CAM_TILT = 0.47             # camera_rotation 0 1 0 0.47 in the world file
DARK_LEVEL = 90             # a pixel is "line" if max(R, G, B) is below this
VIEW_MIN, VIEW_MAX = 0.04, 0.22   # trusted ground distance in front (m)
SAMPLE_POINTS = (0.35, 0.5, 0.65)   # where along a segment we look
VOTES_TO_DECIDE = 4       # votes needed to say "there is a line"
                          # (FIX: was 2, so a single dark pixel (+2) made a line;
                          #  now it takes two)
VOTES_TO_REJECT = 6       # votes needed to say "no line here"
LOOK_DECIDE = 3           # FIX: after looking 10 times, a line needs this many votes
MAX_TURN_RATE = 1.0       # ignore the camera while turning faster (rad/s)

GROUND_DARK = 600           # ground sensor reading over a black line

# --- Motion ----------------------------------------------------------------
CRUISE_SPEED = 0.125         # m/s on straight lines
LOOKAHEAD = 0.03            # pure pursuit look-ahead distance (m) (FIX: was 0.045)
CORNER_SPEED = 0.035        # speed while going round a corner (FIX: was 0.06)
PIVOT_CORNERS = True        # FIX: stop and turn on the spot at corners
LINE_FOLLOW = True          # FIX: steer with the ground sensors mid-segment
LF_CURV = 12.0              # 1/m, steering towards the line when an outer sensor sees it
DEBUG_ROUTE = True
LINE_SEARCH = True          # FIX: line lost mid-segment -> stop and sweep for it
SEARCH_DIST = 0.012         # all ground sensors white this long (m) = line lost
SEARCH_SWEEP = (0.7, -0.7, 1.4, -1.4)   # sweep angles around the segment heading
SAFETY_NET = False          # FIX tried and turned off: with ~15 mm pose error at
                            # nodes it ruled out REAL lines and trapped the robot
NO_LINE_DIST = 0.025        # FIX: all ground sensors white for this long mid-segment = no line
NO_LINE_MARGIN = 0.02       # ... counted only this far from both nodes
REPLAN_DIST = 0.07          # replan this far before reaching the next node
STOP_TOLERANCE = 0.008
SPIN_SPEED = 6.0            # wheel speed when turning on the spot (rad/s)

# --- Targets ---------------------------------------------------------------
# Target squares are 0.14 x 0.14 m, centred on a node, coloured by id
# (cblabhandler.cpp). White (id 6) cannot be told apart from the floor.
TARGET_COLORS = [(1.0, 0.0, 0.0), (0.25, 1.0, 0.0), (1.0, 1.0, 0.0),
                 (1.0, 0.0, 1.0), (0.25, 1.0, 1.0), (1.0, 0.45, 0.0)]
TARGET_OFFSET = 0.04        # sample this far from the node, diagonally,
                            # so we look at the square and not the black line
MIN_SATURATION = 70         # max(R,G,B) - min(R,G,B) for a "coloured" pixel
TARGET_VOTES = 3            # votes needed to accept a target at a node
PLAN_FILE = "planning.path"     # FIX: the assignment asks for a .path file

# --- Map output --------------------------------------------------------------
MAP_FILE = "mapping.map"        # FIX: the assignment asks for a .map file
MAP_COLS, MAP_ROWS = 49, 21

DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]   # east, north, west, south


def wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def edge(a, b):
    return (a, b) if a <= b else (b, a)


def node_xy(n):
    return n[0] * CELL, n[1] * CELL


class MazeMap:
    """Evidence about which grid segments carry a black line."""

    def __init__(self):
        self.votes = {}
        self.driven = set()     # segments we have driven along: certain
        self.fixed = set()      # FIX: decided while standing on a node facing it

    def add(self, e, vote):
        if e in self.driven or e in self.fixed:
            return
        v = self.votes.get(e, 0) + vote
        self.votes[e] = max(-8, min(8, v))

    def decide(self, e, line):
        """FIX: a firm decision made at a node. Before, the decision was put
        exactly on the vote threshold, so one camera sample afterwards made the
        segment 'unknown' again and the robot kept coming back to look at it
        (back and forth 50 times between two nodes on C3-lab)."""
        if e in self.driven:
            return
        self.votes[e] = 8 if line else -8
        self.fixed.add(e)

    def confirm(self, e):
        self.votes[e] = 8
        self.driven.add(e)

    def state(self, e):
        v = self.votes.get(e, 0)
        if v >= VOTES_TO_DECIDE:
            return True
        if v <= -VOTES_TO_REJECT:
            return False
        return None

    def neighbours(self, n):
        for d in DIRS:
            m = (n[0] + d[0], n[1] + d[1])
            if self.state(edge(n, m)):
                yield m

    def unknown_dirs(self, n):
        return [d for d in DIRS
                if self.state(edge(n, (n[0] + d[0], n[1] + d[1]))) is None]

    def write(self, start, targets=None, path=MAP_FILE):
        grid = [[" "] * MAP_COLS for _ in range(MAP_ROWS)]
        cx, cy = MAP_COLS // 2, MAP_ROWS // 2
        for (a, b), v in self.votes.items():
            if v < VOTES_TO_DECIDE:
                continue
            dx, dy = a[0] - start[0], a[1] - start[1]
            if a[1] == b[1]:          # horizontal segment
                row, col, ch = cy + 2 * dy, cx + 2 * dx + 1, "-"
            else:                     # vertical segment
                row, col, ch = cy + 2 * dy + 1, cx + 2 * dx, "|"
            if 0 <= row < MAP_ROWS and 0 <= col < MAP_COLS:
                grid[row][col] = ch
        grid[cy][cx] = "0"
        for tid, n in (targets or {}).items():
            row, col = cy + 2 * (n[1] - start[1]), cx + 2 * (n[0] - start[0])
            if 0 <= row < MAP_ROWS and 0 <= col < MAP_COLS:
                grid[row][col] = str(tid)
        with open(path, "w") as out:
            for row in reversed(grid):    # top line of the file = north
                out.write("".join(row) + "\n")


class Explorer:
    def __init__(self, robot, loc, compass, camera):
        self.robot = robot
        self.dt_ms = int(self.robot.getBasicTimeStep())
        self.dt = self.dt_ms / 1000.0

        self.loc = loc              # localization (no GPS)
        self.compass = compass
        self.camera = camera
        self.ground = []
        for name in ("gs0", "gs1", "gs2"):
            sensor = self.robot.getDevice(name)
            if sensor is not None:
                sensor.enable(self.dt_ms)
                self.ground.append(sensor)

        self.left = self.robot.getDevice("left wheel motor")
        self.right = self.robot.getDevice("right wheel motor")
        for motor in (self.left, self.right):
            motor.setPosition(float("inf"))
            motor.setVelocity(0.0)

        self.cam_w = self.camera.getWidth()
        self.cam_h = self.camera.getHeight()
        self.focal = (self.cam_w / 2.0) / math.tan(self.camera.getFov() / 2.0)

        self.final_time = 300.0
        data = self.robot.getCustomData().split()
        if "FinalTime" in data:
            self.final_time = float(data[data.index("FinalTime") + 1])

        self.map = MazeMap()
        self.path = []          # list of nodes, path[0] = node we left
        self.target = 0         # index in path of the next node
        self.mode = "plan"
        self.spin_heading = None
        self.look_dirs = []
        self.going_home = False     # True once mapping is over
        self.n_targets = 1
        if "NTargets" in data:
            self.n_targets = int(data[data.index("NTargets") + 1])
        self.target_votes = {}      # node -> {id: votes}
        self.waypoints = []         # nodes still to reach after mapping
        self.plan_written = False
        self.frame = 0
        self.started = False
        self.last_write = 0.0
        self.white_run = 0.0
        self.move_time = 0.0        # FIX: time spent driving, for time estimates
        self.moved_cells = 0
        self.reopen_count = 0
        self.lost_run = 0.0
        self.lost_prev = None
        self.no_search = None

    def cell_time(self):
        """FIX: measured seconds per segment (was CELL / (0.8 * CRUISE_SPEED)
        = 1.5 s, too optimistic with stops and pivots at corners)."""
        if self.moved_cells < 5:
            return 2.2
        return max(1.5, self.move_time / self.moved_cells)

    def expected_targets(self):
        # ids 0 .. n-1; white (id 6) cannot be seen on the white floor
        return self.n_targets - (1 if self.n_targets >= 7 else 0)

    # --- sensing -------------------------------------------------------------
    def read_pose(self):
        th = self.loc.th
        self.x = self.loc.x
        self.y = self.loc.y
        if hasattr(self, "th"):
            self.turn_rate = abs(wrap(th - self.th)) / self.dt
        else:
            self.turn_rate = 0.0
        self.th = th
        self.node = (int(round(self.x / CELL)), int(round(self.y / CELL)))

    def to_pixel(self, wx, wy):
        """Project a floor point (world frame) into the camera image."""
        dx = wx - self.x
        dy = wy - self.y
        fx = dx * math.cos(self.th) + dy * math.sin(self.th)
        fy = -dx * math.sin(self.th) + dy * math.cos(self.th)
        if not VIEW_MIN <= fx <= VIEW_MAX:
            return None
        s, c = math.sin(CAM_TILT), math.cos(CAM_TILT)
        ax, az = fx - CAM_X, -CAM_Z
        depth = c * ax - s * az
        up = s * ax + c * az
        if depth <= 0.01:
            return None
        u = self.cam_w / 2.0 - self.focal * fy / depth
        v = self.cam_h / 2.0 - self.focal * up / depth
        if not (1 <= u < self.cam_w - 1 and 1 <= v < self.cam_h - 1):
            return None
        return int(u), int(v)

    def look_with_camera(self):
        image = self.camera.getImage()
        if image is None:
            return
        cam, w = self.camera, self.cam_w
        n = self.node
        for i in range(n[0] - 2, n[0] + 3):
            for j in range(n[1] - 2, n[1] + 3):
                for d in ((1, 0), (0, 1)):
                    a, b = (i, j), (i + d[0], j + d[1])
                    # sample a few points along the segment, away from the
                    # crossing lines at its two ends
                    for f in SAMPLE_POINTS:
                        pix = self.to_pixel((a[0] + d[0] * f) * CELL,
                                            (a[1] + d[1] * f) * CELL)
                        if pix is None:
                            continue
                        u, v = pix
                        # darkest pixel of a small cross around the sample,
                        # so thin far-away lines are not missed
                        level = min(
                            max(cam.imageGetRed(image, w, x, y),
                                cam.imageGetGreen(image, w, x, y),
                                cam.imageGetBlue(image, w, x, y))
                            for x, y in ((u, v), (u - 1, v), (u + 1, v),
                                         (u, v - 1), (u, v + 1)))
                        # a black pixel right on a segment is strong evidence,
                        # a bright one may just be a slightly misplaced sample
                        self.map.add(edge(a, b), 2 if level < DARK_LEVEL else -1)
        # coloured target squares around nearby nodes
        for i in range(n[0] - 1, n[0] + 2):
            for j in range(n[1] - 1, n[1] + 2):
                for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    pix = self.to_pixel(i * CELL + sx * TARGET_OFFSET,
                                        j * CELL + sy * TARGET_OFFSET)
                    if pix is None:
                        continue
                    tid = self.classify(image, *pix)
                    if tid is not None:
                        votes = self.target_votes.setdefault((i, j), {})
                        votes[tid] = votes.get(tid, 0) + 1

    def classify(self, image, u, v):
        """Target id whose colour matches pixel (u, v), or None."""
        cam, w = self.camera, self.cam_w
        r = cam.imageGetRed(image, w, u, v)
        g = cam.imageGetGreen(image, w, u, v)
        b = cam.imageGetBlue(image, w, u, v)
        hi, lo = max(r, g, b), min(r, g, b)
        if hi - lo < MIN_SATURATION:
            return None             # white floor, grey or black line
        rgb = (r / hi, g / hi, b / hi)
        best, best_d = None, 1e9
        for tid, col in enumerate(TARGET_COLORS):
            d = sum((x - y) ** 2 for x, y in zip(rgb, col))
            if d < best_d:
                best, best_d = tid, d
        return best if best_d < 0.25 else None

    def targets(self):
        """id -> node of every target seen well enough (target 0 = start)."""
        found = {0: self.start}
        best = {}
        for node, votes in self.target_votes.items():
            tid = max(votes, key=votes.get)
            if tid == 0 or tid >= self.n_targets or votes[tid] < TARGET_VOTES \
                    or node == self.start:      # FIX: the start is target 0 only
                continue
            if tid not in best or votes[tid] > best[tid][0]:
                best[tid] = (votes[tid], node)
        for tid, (_, node) in best.items():
            found[tid] = node
        return found

    def track_nodes(self):
        """Remember every segment the robot actually drove along."""
        cx, cy = node_xy(self.node)
        if math.hypot(cx - self.x, cy - self.y) > 0.03:
            return
        last = self.last_node
        if last is not None and abs(last[0] - self.node[0]) + abs(last[1] - self.node[1]) == 1:
            self.map.confirm(edge(last, self.node))
            self.moved_cells += 1
        self.last_node = self.node

    def check_ground(self):
        """Centre ground sensor on black while mid-segment confirms the line."""
        if len(self.ground) < 3:
            return
        fx = self.x + 0.03 * math.cos(self.th)
        fy = self.y + 0.03 * math.sin(self.th)
        gx, gy = fx / CELL, fy / CELL
        on_x = abs(gx - round(gx)) < 0.05
        on_y = abs(gy - round(gy)) < 0.05
        if on_x == on_y:
            return              # near a node or off the grid lines
        if self.ground[1].getValue() > GROUND_DARK:
            return
        if on_x:
            a = (int(round(gx)), int(math.floor(gy)))
            self.map.add(edge(a, (a[0], a[1] + 1)), 1)
        else:
            a = (int(math.floor(gx)), int(round(gy)))
            self.map.add(edge(a, (a[0] + 1, a[1])), 1)

    # --- planning ------------------------------------------------------------
    def plan(self, start, heading, goal_test, shortest=False, allow_unknown=False):
        """Dijkstra over known segments; turning costs a little extra.

        With shortest=True turns only break ties, so the route has the
        minimum number of segments."""
        h0 = int(round(heading / (math.pi / 2))) % 4
        best = {(start, h0): 0.0}
        prev = {(start, h0): None}
        queue = [(0.0, start, h0)]
        while queue:
            cost, n, h = heapq.heappop(queue)
            if cost > best[(n, h)]:
                continue
            if goal_test(n):
                path = []
                state = (n, h)
                while state is not None:
                    path.append(state[0])
                    state = prev[state]
                return list(reversed(path))
            for k, d in enumerate(DIRS):
                m = (n[0] + d[0], n[1] + d[1])
                st = self.map.state(edge(n, m))
                if not (st or (allow_unknown and st is None)):
                    continue
                turn = (k - h) % 4
                if shortest:
                    penalty = {0: 0.0, 1: 0.01, 3: 0.01, 2: 0.03}[turn]
                else:
                    penalty = {0: 0.0, 1: 0.3, 3: 0.3, 2: 1.5}[turn]
                c2 = cost + 1.0 + penalty
                if c2 < best.get((m, k), 1e9):
                    best[(m, k)] = c2
                    prev[(m, k)] = (n, h)
                    heapq.heappush(queue, (c2, m, k))
        return None

    def choose_route(self, start, heading):
        """Mapping: closest node with unseen segments. Afterwards: next waypoint."""
        if not self.going_home:
            t_left = self.final_time - self.robot.getTime()
            route = self.plan(start, heading, self.map.unknown_dirs)
            if route is not None:
                home = self.plan(route[-1], heading, lambda n: n == self.start)
                needed = (len(route) + len(home or [])) * self.cell_time() + 5
                if needed < t_left:
                    g = route[-1]
                    if DEBUG_ROUTE:
                        print("[route] t=%.1f %s -> %s unknown %s votes %s" % (
                            self.robot.getTime(), start, g, self.map.unknown_dirs(g),
                            [self.map.votes.get(edge(g, (g[0] + d[0], g[1] + d[1])), 0)
                             for d in self.map.unknown_dirs(g)]))
                    return route
            elif self.reopen_count < 2 and len(self.targets()) < self.expected_targets() \
                    and t_left > 60:
                # FIX: nothing left to explore but targets are missing: some
                # "no line" decisions were wrong; forget them and look again
                self.reopen_count += 1
                n = 0
                for e, v in list(self.map.votes.items()):
                    if v < 0 and e not in self.map.driven:
                        self.map.votes[e] = 0
                        self.map.fixed.discard(e)
                        n += 1
                print("[fix] %d of %d targets found: re-opened %d rejected segments"
                      % (len(self.targets()), self.expected_targets(), n))
                if n:
                    return self.choose_route(start, heading)
            self.going_home = True
            print("Mapping finished at %.1f s" % self.robot.getTime())
            self.finish_mapping(start, heading)
        while self.waypoints and self.waypoints[0] == start:
            self.waypoints.pop(0)
        if not self.waypoints:
            return None
        goal = self.waypoints[0]
        route = self.plan(start, heading, lambda n: n == goal, shortest=True)
        if route is None:
            # FIX: no known route (e.g. a segment was wrongly rejected):
            # allow segments we are not sure about instead of standing still
            route = self.plan(start, heading, lambda n: n == goal, shortest=True,
                              allow_unknown=True)
            print("[fix] no known route to %s, trying unsure segments: %s"
                  % (goal, "found" if route else "none"))
            if route is None and not getattr(self, "reopened", False):
                # never stand still: forget every "no line" decision that was
                # not driven and look again
                self.reopened = True
                for e, v in list(self.map.votes.items()):
                    if v < 0 and e not in self.map.driven:
                        self.map.votes[e] = 0
                route = self.plan(start, heading, lambda n: n == goal, shortest=True,
                                  allow_unknown=True)
                print("[fix] re-opened rejected segments: route %s" % ("found" if route else "none"))
            if route is None:
                self.waypoints.pop(0)   # skip this goal rather than wait forever
        return route

    # --- planning the tour -----------------------------------------------------
    def bfs(self, src):
        dist, prev = {src: 0}, {src: None}
        queue = [src]
        for n in queue:
            for m in self.map.neighbours(n):
                if m not in dist:
                    dist[m] = dist[n] + 1
                    prev[m] = n
                    queue.append(m)
        return dist, prev

    def best_tour(self, targets):
        """Shortest closed walk 0 -> every target -> 0 over the known map.

        Returns (order of target ids, list of nodes, length in cells)."""
        ids = sorted(targets)
        trees = {t: self.bfs(targets[t]) for t in ids}
        reach = [t for t in ids if t == 0 or targets[t] in trees[0][0]]
        for t in ids:
            if t not in reach:
                print("Target %d at %s is not reachable on the map, skipped"
                      % (t, targets[t]))
        best_len, best_order = None, [0, 0]
        for perm in itertools.permutations([t for t in reach if t != 0]):
            order = (0,) + perm + (0,)
            length = sum(trees[a][0][targets[b]] for a, b in zip(order, order[1:]))
            if best_len is None or length < best_len:
                best_len, best_order = length, list(order)
        nodes = [targets[0]]
        for a, b in zip(best_order, best_order[1:]):
            prev = trees[a][1]
            leg, n = [], targets[b]
            while n != targets[a]:
                leg.append(n)
                n = prev[n]
            nodes += reversed(leg)
        return best_order, nodes, best_len or 0

    def write_plan(self, nodes):
        sx, sy = self.start
        ids = {n: t for t, n in self.targets().items()}
        with open(PLAN_FILE, "w") as out:
            for n in nodes:
                # "#n" marks a target cell (optional in the assignment)
                tag = " #%d" % ids[n] if n in ids else ""
                out.write("%d %d%s\n" % (n[0] - sx, n[1] - sy, tag))
        self.plan_written = True

    def finish_mapping(self, here, heading):
        targets = self.targets()
        print("Targets found:", {t: (n[0] - self.start[0], n[1] - self.start[1])
                                 for t, n in sorted(targets.items())},
              "expected", self.n_targets)
        order, nodes, length = self.best_tour(targets)
        print("Shortest closed path: order", order, "length", length, "cells")
        self.write_plan(nodes)
        self.map.write(self.start, targets)

        # drive the tour only if there is time for going home and the tour
        home = self.plan(here, heading, lambda n: n == self.start, shortest=True)
        t_home = len(home or []) * self.cell_time() + 5
        t_tour = len(nodes) * self.cell_time() + 3 * len(order) + 5
        t_left = self.final_time - self.robot.getTime()
        if t_home + t_tour < t_left:
            print("Driving home, then the planned tour")
            self.waypoints = [self.start] + [targets[t] for t in order[1:]]
        else:
            print("Not enough time to drive the tour, just going home")
            self.waypoints = [self.start]

    # --- motion ----------------------------------------------------------------
    def drive(self, v, w):
        left = (v - w * AXLE_LENGTH / 2.0) / WHEEL_RADIUS
        right = (v + w * AXLE_LENGTH / 2.0) / WHEEL_RADIUS
        scale = max(1.0, abs(left) / MAX_WHEEL_SPEED, abs(right) / MAX_WHEEL_SPEED)
        self.left.setVelocity(left / scale)
        self.right.setVelocity(right / scale)

    def stop(self):
        self.left.setVelocity(0.0)
        self.right.setVelocity(0.0)

    def lookahead_point(self):
        """Point LOOKAHEAD ahead along the path, from the closest path point."""
        pts = [node_xy(n) for n in self.path]
        i = max(1, self.target)
        ax, ay = pts[i - 1]
        bx, by = pts[i]
        sx, sy = bx - ax, by - ay
        t = ((self.x - ax) * sx + (self.y - ay) * sy) / (CELL * CELL)
        t = max(0.0, min(1.0, t))
        remaining = LOOKAHEAD + 0.0
        px, py = ax + sx * t, ay + sy * t
        seg_left = (1.0 - t) * CELL
        while remaining > seg_left and i + 1 < len(pts):
            remaining -= seg_left
            i += 1
            px, py = pts[i - 1]
            seg_left = CELL
        if i < len(pts):
            bx, by = pts[i]
            ux, uy = (bx - px) / max(1e-9, math.hypot(bx - px, by - py)), \
                (by - py) / max(1e-9, math.hypot(bx - px, by - py))
            step = min(remaining, math.hypot(bx - px, by - py))
            px, py = px + ux * step, py + uy * step
        return px, py

    def no_line_check(self):
        """FIX: drive only on real lines. If all three ground sensors stay
        white in the middle of the segment being driven, the line is not
        there: forget it, and go back to the node we came from."""
        if len(self.ground) < 3 or self.target < 1 or self.target >= len(self.path):
            self.white_run = 0.0
            return False
        a, b = self.path[self.target - 1], self.path[self.target]
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            self.white_run = 0.0
            return False
        ax, ay = node_xy(a)
        ux, uy = (b[0] - a[0]), (b[1] - a[1])
        sx = self.x + 0.03 * math.cos(self.th)      # centre ground sensor
        sy = self.y + 0.03 * math.sin(self.th)
        along = (sx - ax) * ux + (sy - ay) * uy
        across = abs(-(sx - ax) * uy + (sy - ay) * ux)
        heading_ok = abs(wrap(self.th - math.atan2(uy, ux))) < 0.15
        white = all(g.getValue() > GROUND_DARK for g in self.ground)
        if heading_ok and across < 0.008 and NO_LINE_MARGIN < along < CELL - NO_LINE_MARGIN and white:
            prev = getattr(self, "prev_sensor", None)
            if prev is not None:
                self.white_run += math.hypot(sx - prev[0], sy - prev[1])
            self.prev_sensor = (sx, sy)
            if self.white_run > NO_LINE_DIST:
                e = edge(a, b)
                # first time: back to "unknown" so the camera looks again from
                # the node; second time on the same segment: no line for sure
                self.suspect = getattr(self, "suspect", set())
                self.map.votes[e] = -8 if e in self.suspect else 0
                self.suspect.add(e)
                self.map.driven.discard(e)
                self.n_no_line = getattr(self, "n_no_line", 0) + 1
                print("[fix] no line between %s and %s at %.1f s: back to %s"
                      % (a, b, self.robot.getTime(), a))
                self.white_run = 0.0
                self.prev_sensor = None
                self.stop()
                self.path = [b, a]      # drive back to the node we left
                self.target = 1
                return True
        else:
            self.white_run = 0.0
            self.prev_sensor = None
        return False

    def follow(self):
        if SAFETY_NET and self.no_line_check():
            return
        if LINE_SEARCH and self.line_lost():
            return
        gx, gy = node_xy(self.path[self.target])
        dist_next = math.hypot(gx - self.x, gy - self.y)
        # FIX: stop on every node where the path turns and pivot there,
        # instead of cutting the corner with an arc (arcs left the line and
        # turned along-track error into cross-track error)
        last = self.target == len(self.path) - 1 or \
            (PIVOT_CORNERS and self.turns_at(self.target))

        if not last and dist_next < REPLAN_DIST:
            self.replan_from(self.path[self.target])
            return

        if last:
            if dist_next < STOP_TOLERANCE:
                self.stop()
                self.mode = "arrived"
                return
            # aim straight at the final node and slow down near it
            alpha = wrap(math.atan2(gy - self.y, gx - self.x) - self.th)
            if abs(alpha) > math.pi / 2 and dist_next < 0.02:
                self.stop()             # overshot slightly: good enough
                self.mode = "arrived"
                return
            if abs(alpha) > 0.35 and dist_next > 0.015:
                # FIX: turn on the spot towards the node instead of arcing
                self.after_spin = "follow"
                self.start_spin(math.atan2(gy - self.y, gx - self.x))
                return
            v = min(CRUISE_SPEED, max(0.02, 1.2 * dist_next))
            curvature = 2.0 * math.sin(alpha) / max(dist_next, LOOKAHEAD)
        else:
            px, py = self.lookahead_point()
            alpha = wrap(math.atan2(py - self.y, px - self.x) - self.th)
            dist = math.hypot(px - self.x, py - self.y)
            curvature = 2.0 * math.sin(alpha) / max(dist, 1e-3)
            v = CRUISE_SPEED / (1.0 + 0.04 * abs(curvature))
            for i in (self.target - 1, self.target):
                cx, cy = node_xy(self.path[i])
                if self.turns_at(i) and math.hypot(cx - self.x, cy - self.y) < 0.11:
                    v = min(v, CORNER_SPEED)

        curvature = self.line_follow(curvature)
        if abs(alpha) > 1.6:
            self.after_spin = "follow"
            self.start_spin(math.atan2(gy - self.y, gx - self.x))
            return
        self.drive(v, v * curvature)

    def segment_frame(self):
        """(a, b, along of the centre ground sensor) for the segment being
        driven, or None near nodes / on bends."""
        if len(self.ground) < 3 or self.target < 1 or self.target >= len(self.path):
            return None
        a, b = self.path[self.target - 1], self.path[self.target]
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            return None
        ux, uy = b[0] - a[0], b[1] - a[1]
        ax, ay = node_xy(a)
        sx = self.x + 0.03 * math.cos(self.th)
        sy = self.y + 0.03 * math.sin(self.th)
        return a, b, (sx - ax) * ux + (sy - ay) * uy

    def line_lost(self):
        """FIX: all ground sensors white for a while in the middle of the
        segment being driven: the robot drifted beside the line (pose error).
        Stop and sweep for the line instead of driving on blind."""
        f = self.segment_frame()
        if f is None:
            self.lost_run = 0.0
            self.lost_prev = None
            return False
        a, b, along = f
        seg_th = math.atan2(b[1] - a[1], b[0] - a[0])
        white = all(g.getValue() > GROUND_DARK for g in self.ground)
        if not white or not 0.02 < along < CELL - 0.02 \
                or abs(wrap(self.th - seg_th)) > 0.3 or self.no_search == edge(a, b):
            self.lost_run = 0.0
            self.lost_prev = None
            return False
        if self.lost_prev is not None:
            self.lost_run += math.hypot(self.x - self.lost_prev[0], self.y - self.lost_prev[1])
        self.lost_prev = (self.x, self.y)
        if self.lost_run < SEARCH_DIST:
            return False
        self.lost_run = 0.0
        self.lost_prev = None
        self.stop()
        self.search = {"seg": (a, b), "base": seg_th, "i": 0}
        self.mode = "search"
        print("[fix] line lost between %s and %s at %.1f s: searching" % (a, b, self.robot.getTime()))
        return True

    def search_line(self):
        a, b = self.search["seg"]
        vertical = a[0] == b[0]
        perp = 0 if vertical else 1
        line = (a[0] if vertical else a[1]) * CELL
        dark = [g.getValue() < GROUND_DARK for g in self.ground]
        if any(dark):
            k = 1 if dark[1] else dark.index(True)
            ax, ay = node_xy(a)
            ux, uy = b[0] - a[0], b[1] - a[1]
            px, py = self.loc.ekf.sensor_point(k)
            along = (px - ax) * ux + (py - ay) * uy
            if 0.012 < along < CELL - 0.012:
                self.stop()
                shift = self.loc.snap_to_line(k, perp, line)
                self.read_pose()
                print("[fix] line found again at %.1f s, pose moved %.1f mm"
                      % (self.robot.getTime(), shift * 1000))
                self.mode = "follow"
                return
        seq = SEARCH_SWEEP
        i = self.search["i"]
        if i >= len(seq):
            # no line here at all: forget the segment and go back
            e = edge(a, b)
            print("[fix] no line found between %s and %s: going back" % (a, b))
            if e not in self.map.driven:
                self.map.votes[e] = 0       # unsure again: the camera decides
                self.map.fixed.discard(e)
            self.no_search = e
            self.stop()
            self.path = [b, a]
            self.target = 1
            self.mode = "follow"
            return
        err = wrap(self.search["base"] + seq[i] - self.th)
        if abs(err) < 0.05:
            self.search["i"] = i + 1
            return
        speed = 2.0 if err > 0 else -2.0
        self.left.setVelocity(-speed)
        self.right.setVelocity(speed)

    def line_follow(self, curvature):
        """FIX: on a straight stretch, steer with the ground sensors so the
        robot stays ON the line (the pose alone let it drift 2-3 cm beside
        the line, where the sensors see only white and nothing corrects it)."""
        if not LINE_FOLLOW or len(self.ground) < 3 or self.target < 1:
            return curvature
        a, b = self.path[self.target - 1], self.path[self.target]
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            return curvature
        ux, uy = b[0] - a[0], b[1] - a[1]
        if abs(wrap(self.th - math.atan2(uy, ux))) > 0.5:
            return curvature
        ax, ay = node_xy(a)
        sx = self.x + 0.03 * math.cos(self.th)
        sy = self.y + 0.03 * math.sin(self.th)
        along = (sx - ax) * ux + (sy - ay) * uy
        if not 0.025 < along < CELL - 0.025:
            return curvature            # crossing lines near the nodes
        dark = [g.getValue() < GROUND_DARK for g in self.ground]   # left, centre, right
        if dark[0] and not dark[2]:
            return LF_CURV if not dark[1] else LF_CURV / 2      # line is to the left
        if dark[2] and not dark[0]:
            return -LF_CURV if not dark[1] else -LF_CURV / 2    # line is to the right
        if dark[1]:
            return 0.0                  # centred on the line: go straight
        return curvature                # lost: fall back on the pose

    def turns_at(self, i):
        if i <= 0 or i + 1 >= len(self.path):
            return False
        a, b, c = self.path[i - 1], self.path[i], self.path[i + 1]
        return (b[0] - a[0], b[1] - a[1]) != (c[0] - b[0], c[1] - b[1])

    def replan_from(self, node):
        """Called just before reaching `node`: decide where to go next."""
        incoming = self.path[self.target - 1] if self.target > 0 else None
        heading = self.th
        if incoming is not None:
            heading = math.atan2(node[1] - incoming[1], node[0] - incoming[0])
        route = self.choose_route(node, heading)
        if route is None or len(route) < 2:
            # stop at this node (goal reached, or nothing reachable)
            self.path = ([incoming] if incoming else []) + [node]
            self.target = len(self.path) - 1
            return
        nxt = route[1]
        if incoming is not None and nxt == incoming:
            # dead end ahead: stop on the node, then turn around
            self.path = [incoming, node]
            self.target = 1
            return
        self.path = ([incoming] if incoming else []) + route
        self.target = len(self.path) - len(route) + 1
        if PIVOT_CORNERS and incoming is not None and \
                (node[0] - incoming[0], node[1] - incoming[1]) != (nxt[0] - node[0], nxt[1] - node[1]):
            # FIX: the new route turns at `node`: stop there and pivot
            # (before, the robot cut this corner with an arc)
            self.target -= 1

    def start_spin(self, heading):
        self.spin_heading = heading
        self.mode = "spin"

    def spin(self):
        err = wrap(self.spin_heading - self.th)
        if abs(err) < 0.06:
            self.stop()
            self.mode = self.after_spin
            return
        speed = max(0.8, min(SPIN_SPEED, 6.0 * abs(err)))
        speed = speed if err > 0 else -speed
        self.left.setVelocity(-speed)
        self.right.setVelocity(speed)

    def at_node(self):
        """Robot is stopped on a node: look at unseen segments, then go on."""
        here = self.node
        unknown = self.map.unknown_dirs(here)
        if unknown and not self.going_home:
            # face the unseen segment nearest to the current heading
            d = min(unknown, key=lambda d: abs(wrap(math.atan2(d[1], d[0]) - self.th)))
            target = math.atan2(d[1], d[0])
            if abs(wrap(target - self.th)) > 0.1:
                self.after_spin = "arrived"
                self.start_spin(target)
                return
            # facing it and still unsure after a moment: trust what we see
            self.look_dirs.append(d)
            # FIX: the ground sensors sit 3 cm ahead, on the faced segment
            # (clear of the crossing lines at the node): dark = the line is there
            if len(self.ground) == 3 and self.look_dirs.count(d) > 3 and \
                    self.ground[1].getValue() < GROUND_DARK:
                e = edge(here, (here[0] + d[0], here[1] + d[1]))
                self.map.decide(e, True)
            if self.look_dirs.count(d) > 10:
                e = edge(here, (here[0] + d[0], here[1] + d[1]))
                # FIX: only call it a line when the evidence is clearly positive
                self.map.decide(e, self.map.votes.get(e, 0) >= LOOK_DECIDE)
            self.stop()
            return
        self.look_dirs = []

        route = self.choose_route(here, self.th)
        if route is None or len(route) < 2:
            if here == self.start:
                self.mode = "done"
            return
        self.path = route
        self.target = 1
        first = math.atan2(route[1][1] - here[1], route[1][0] - here[0])
        if abs(wrap(first - self.th)) > 0.25:
            self.after_spin = "follow"
            self.start_spin(first)
        else:
            self.mode = "follow"

    # --- main loop -------------------------------------------------------------
    def step(self):
        """One control step. Call it once per robot.step(); False = finished."""
        if not self.loc.update():
            self.stop()             # localization still starting up
            return True
        if not self.started:
            self.started = True
            self.read_pose()
            self.start = self.node      # (0, 0): the start is the origin
            self.last_node = self.node
            self.after_spin = "arrived"
            self.mode = "arrived"
            print("C4: start node", self.start, "time limit", self.final_time)
            return True

        self.read_pose()
        self.frame += 1
        # FIX: the supervisor writes customData after the robot has started,
        # so read FinalTime / NTargets again until they show up
        if not getattr(self, "got_data", False):
            data = self.robot.getCustomData().split()
            if "NTargets" in data:
                self.n_targets = int(data[data.index("NTargets") + 1])
                self.final_time = float(data[data.index("FinalTime") + 1]) if "FinalTime" in data else self.final_time
                self.got_data = True
                print("[fix] customData: time limit %.0f, %d targets" % (self.final_time, self.n_targets))
        # FIX: use the camera only while a ground sensor is on a line: then the
        # pose (and so the projection of the grid into the image) is reliable
        on_line = not self.ground or any(g.getValue() < GROUND_DARK for g in self.ground)
        if self.frame % 2 == 0 and self.turn_rate < MAX_TURN_RATE and on_line \
                and self.mode != "search":
            self.look_with_camera()
        if self.mode in ("follow", "spin", "search"):
            self.move_time += self.dt
        self.check_ground()
        self.track_nodes()

        t = self.robot.getTime()
        if t - self.last_write > 2.0:
            targets = self.targets()
            self.map.write(self.start, targets)
            if not self.plan_written:
                # provisional plan, in case the run is cut short
                self.write_plan(self.best_tour(targets)[1])
                self.plan_written = False
            self.last_write = t

        if self.mode == "follow":
            if self.target >= len(self.path):
                self.mode = "arrived"
            else:
                self.follow()
        elif self.mode == "spin":
            self.spin()
        elif self.mode == "search":
            self.search_line()
        elif self.mode == "arrived":
            self.stop()
            self.at_node()
        elif self.mode == "done":
            return False

        if t > self.final_time - 1.0:
            return False
        return True

    def finish(self):
        """Stop the robot and write the output files."""
        self.stop()
        targets = self.targets()
        self.map.write(self.start, targets)
        if not self.plan_written:       # ran out of time while mapping
            order, nodes, length = self.best_tour(targets)
            print("Shortest closed path: order", order, "length", length, "cells")
            self.write_plan(nodes)
        print("C4: finished at %.1f s, wrote %s and %s"
              % (self.robot.getTime(), os.path.abspath(MAP_FILE),
                 os.path.abspath(PLAN_FILE)))


explorer = Explorer(robot, loc, compass, camera)


# Main loop:
# - perform simulation steps until Webots is stopping the controller
while robot.step(timestep) != -1:
    # Read the sensors:
    # Enter here functions to read sensor data, like:
    #  val = ds.getValue()
    
    #if(robot.getTime()>10.0):
    #    exit(0)


    # Process sensor data here.

    # Enter here functions to send actuator commands, like:
    #  motor.setPosition(10.0)
    frame = camera.getImage()

    # (added) mapping / planning / driving
    if not explorer.step():
        break
    # print(robot.getCustomData())

# Enter here exit cleanup code.
explorer.finish()
loc.close()             # prints the localization summary (error if DEBUG_GPS)
