"""Webots controller: Trémaux/BFS, encoder straight moves and turns.
The camera and ground sensors remain active. Mapping uses a logical heading.
"""

from collections import deque
import os
import math
from controller import Robot

# -------------------------------------------------------------
# CONSTANTS & CONFIGURATION
# -------------------------------------------------------------
# MASTER DEBUG SWITCH: True = enable debug; False = disable all debug logs.
DEBUG = False

# Optional fine-tuning (only active when DEBUG = True).
DEBUG_MAP_EVERY_STEP = True  # False: maps only at decision/scan/movement boundaries
DEBUG_ENCODERS = True        # Straight/turn tuning logs
DEBUG_ENCODER_EVERY_N_STEPS = 10  # 0 = only start/end summaries
DEBUG_BFS = True             # Detailed BFS logs
DEBUG_EXPORT_MAP = True      # Path map and final exported map in the console

# Calibration is independent of DEBUG; its measurements remain visible.
CALIBRATION_MODE = False    # True: manual measurement instead of maze exploration

def debug_print(*args, **kwargs):
    if DEBUG:
        print(*args, **kwargs)

robot = Robot()
timestep = int(robot.getBasicTimeStep())

MAX_SPEED = 6.28
BLACK_RGB_THRESHOLD = 120
UNEXPLORED_SYMBOL = "u"   # Rest of the grid (completely unknown)
FRONTIER_SYMBOL = "?"     # Paths detected at junctions but not yet explored

# Encoder targets in radians of wheel rotation, NOT absolute sensor values.
# Initial estimates from the old 0.082 m / 0.146 m and assumed wheel radius 0.0205 m.
FIRST_STRAIGHT_ENCODER = 4.00
DEFAULT_STRAIGHT_ENCODER = 7.5
# Initial map orientation: 0=North, 1=East, 2=South, 3=West.
INITIAL_GRID_HEADING = 1  # Assumes the original initial bearing was 0 degrees (East).

# Turn targets in signed wheel radians (relative to the start of each turn).
# Left/right targets supplied by user; U-turn target retained.
# Latest log measured U-turn L=-4.47764, R=4.47764 rad at completion.
LEFT_TURN_ENCODERS = (3.0144, 7.45)
RIGHT_TURN_ENCODERS = (7.45, 3.0144)
TURN180_ENCODERS = (-4.47136, 4.47136)
TURN_SLOWDOWN_FRACTION = 0.12
TURN_MIN_SPEED_FACTOR = 0.18
TURN_TIMEOUT_SECONDS = 8.0
# Relative mean wheel rotation after a turn (rad).
# Latest log: 1 step at (5.652, 3.140), 7 steps at (6.28, 6.28), dt=0.016 s.
# Integrated commanded L=0.793792, R=0.753600; mean=0.773696 rad.
# Estimate, not a sensor measurement: old POST_TURN did not read encoders.
POST_TURN_ENCODER = 0.773696
POST_TURN_GROUND_CORRECTION = True
TURN_INNER_RATIO = 0.4
TURN180_SPEED_RATIO = 0.5
CAMERA_SCAN_FRAMES = 3
MAX_STATE_ACTION_REPEATS = 2

# Straight movement control / calibration.
ENCODER_HEADING_KP = 1.0
# Suppress ground correction only near a camera-detected lateral junction.
# Fractions of the current straight encoder target (initial estimates; tune in Webots).
JUNCTION_GROUND_OFF_START = 0.48
JUNCTION_GROUND_OFF_END = 0.62
SLOWDOWN_ENCODER_RAD = 0.8
MIN_STRAIGHT_SPEED = 1.0
STRAIGHT_TIMEOUT_SECONDS = 12.0
SETTLE_STEPS = 2
CALIBRATION_SPEED = 1.5

step_counter = 0
is_first_movement = True           # Flag to identify the first movement
path_history = []

# =============================================================
# MAPPING VARIABLES (VIRTUAL MAP)
# =============================================================
grid_map = {}      # Dictionary {(x, y): visit_count}
blocked_cells = set()  # Cells known to be inaccessible (wall)
midpoint_markers = set()  # Midpoints indicating a junction/turn
frontier_cells = set()  # Open cells detected but not yet visited
junction_links = {}  # junction -> set of adjacent corridor cells positively observed
empty_scan_states = set()  # (x,y,heading), not a permanent cell blacklist
scan_conflicts = set()  # Known junction ahead but camera currently sees no path
state_action_attempts = {}  # Anti-loop guard, reset on new map evidence
grid_x = 0         # Logical X position
grid_y = 0         # Logical Y position
grid_heading = INITIAL_GRID_HEADING
start_junction = None  # First [o] junction encountered = 'I' (start) cell in the map file

# Motors
left_motor = robot.getDevice('left wheel motor')
right_motor = robot.getDevice('right wheel motor')
left_motor.setPosition(float('inf'))
right_motor.setPosition(float('inf'))
left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)

# Sensors
camera = robot.getDevice('camera')
camera.enable(timestep)
left_encoder = robot.getDevice('left wheel sensor')
right_encoder = robot.getDevice('right wheel sensor')
left_encoder.enable(timestep)
right_encoder.enable(timestep)

# Ground Sensors
gs_left = robot.getDevice('gs0')      # Left Sensor
gs_center = robot.getDevice('gs1')    # Center Sensor
gs_right = robot.getDevice('gs2')     # Right Sensor

gs_left.enable(timestep)
gs_center.enable(timestep)
gs_right.enable(timestep)

# Black detection threshold for ground sensors (low value = black line)
GROUND_BLACK_THRESHOLD = 400


# -------------------------------------------------------------
# NAVIGATION AND COORDINATE TOOLS
# -------------------------------------------------------------
def step_from_heading(x, y, heading):
    """Returns the neighboring cell from a logical heading."""
    if heading == 0:
        return x, y + 1
    if heading == 1:
        return x + 1, y
    if heading == 2:
        return x, y - 1
    if heading == 3:
        return x - 1, y
    raise ValueError(f"Invalid logical heading: {heading}")

def get_target_coord(x, y, heading, action):
    """Computes the target cell by systematically advancing 2 cells (midpoint [o] + target cell)."""
    mid_x, mid_y = step_from_heading(x, y, heading)

    if action == "STRAIGHT":
        return step_from_heading(mid_x, mid_y, heading)

    if action == "LEFT":
        new_h = (heading - 1) % 4
        return step_from_heading(mid_x, mid_y, new_h)

    if action == "RIGHT":
        new_h = (heading + 1) % 4
        return step_from_heading(mid_x, mid_y, new_h)

    if action == "TURN180":
        new_h = (heading + 2) % 4
        return step_from_heading(x, y, new_h)

    raise ValueError(f"Unknown action: {action}")

def get_branch_probe_coord(x, y, heading, action):
    """Target cell observed by the camera (always 2 cells away via the midpoint)."""
    mid_x, mid_y = step_from_heading(x, y, heading)

    if action == "STRAIGHT":
        return step_from_heading(mid_x, mid_y, heading)
    if action == "LEFT":
        return step_from_heading(mid_x, mid_y, (heading - 1) % 4)
    if action == "RIGHT":
        return step_from_heading(mid_x, mid_y, (heading + 1) % 4)

    raise ValueError(f"Unknown branch action: {action}")

def mark_lateral_corridor_walls(x, y, heading):
    """Marks lateral cells as empty for a corridor, unless already known to be open/visited."""
    global blocked_cells, frontier_cells
    for side_heading in ((heading - 1) % 4, (heading + 1) % 4):
        sx, sy = step_from_heading(x, y, side_heading)
        if (sx, sy) in frontier_cells:
            continue
        if (sx, sy) in grid_map:
            continue
        if (sx, sy) in midpoint_markers:
            continue
        blocked_cells.add((sx, sy))

# =============================================================
# BFS: SHORTEST PATH TO THE NEAREST '?' FRONTIER
# =============================================================
# The robot's state is (x, y, heading) because the heading determines where the
# midpoint ahead is located. Actions: STRAIGHT / LEFT / RIGHT (via the midpoint)
# and TURN180 (in-place U-turn). Each action costs 1.
ACTION_ORDER = ("STRAIGHT", "LEFT", "RIGHT", "TURN180")   # Exploration order = tie-breaking priority
HEADING_NAMES = {0: "North", 1: "East", 2: "South", 3: "West"}

def bfs_log(message):
    if DEBUG and DEBUG_BFS:
        print(message)

def is_walkable_node(cell):
    # A corridor previously suspected of being a dead end is still traversable.
    return (cell == (0, 0) or cell in grid_map or cell in frontier_cells
            or cell == (grid_x, grid_y))


def apply_virtual_move(x, y, heading, action):
    if action == "TURN180":
        return x, y, (heading + 2) % 4, None
    mid = step_from_heading(x, y, heading)
    links = junction_links.get(mid, set())
    if (x, y) not in links:
        return None
    new_heading = (heading + {"STRAIGHT": 0, "LEFT": -1, "RIGHT": 1}[action]) % 4
    nx, ny = step_from_heading(*mid, new_heading)
    if (nx, ny) not in links or not is_walkable_node((nx, ny)):
        return None
    return nx, ny, new_heading, mid

def bfs_nearest_frontier(start_state, available_moves, forbid_turn180=False):
    """BFS from start_state. Returns (found_frontiers, parents, distances, num_expanded_states).

    - At the start, only actually open actions (camera) are allowed + TURN180.
    - Never expands beyond a frontier (its neighborhood is still unknown).
    - 'found_frontiers' is sorted by increasing distance (BFS discovery order).
    """
    sx, sy, _ = start_state
    queue = deque([start_state])
    parent = {start_state: None}      # state -> (previous_state, action)
    dist = {start_state: 0}
    found = []
    expanded = 0

    while queue:
        state = queue.popleft()
        x, y, h = state
        expanded += 1

        if (x, y) in frontier_cells and (x, y) != (sx, sy):
            found.append(state)
            continue

        for action in ACTION_ORDER:
            if state == start_state:
                if action == "TURN180":
                    if forbid_turn180:
                        continue
                elif action not in available_moves:
                    continue

            result = apply_virtual_move(x, y, h, action)
            if result is None:
                continue
            nx, ny, nh, _ = result
            next_state = (nx, ny, nh)
            if next_state in parent:
                continue
            parent[next_state] = (state, action)
            dist[next_state] = dist[state] + 1
            queue.append(next_state)

    return found, parent, dist, expanded

def reconstruct_actions(parent, state):
    """Backtracks through parents. Returns [(action, state_after_action), ...] in execution order."""
    steps = []
    while parent[state] is not None:
        previous, action = parent[state]
        steps.append((action, state))
        state = previous
    steps.reverse()
    return steps

def plan_to_nearest_frontier(available_moves):
    """Plans the path to the nearest frontier. Returns the 1st action, or None."""
    start = (grid_x, grid_y, grid_heading)
    # If we just made a U-turn, do not repeat it (avoids going in circles).
    forbid_turn180 = len(path_history) > 0 and path_history[-1] == "TURN180"

    bfs_log("\n" + "=" * 70)
    bfs_log("=== BFS: SEARCHING FOR THE NEAREST FRONTIER ===")
    bfs_log("=" * 70)
    bfs_log(f"  [BFS] Start: cell ({grid_x}, {grid_y}) | heading {HEADING_NAMES[grid_heading]}")
    bfs_log(f"  [BFS] Allowed actions at start: {list(available_moves)}"
            f"{'' if forbid_turn180 else ' + TURN180'}")
    bfs_log(f"  [BFS] Known frontiers ({len(frontier_cells)}): {sorted(frontier_cells)}")

    found, parent, dist, expanded = bfs_nearest_frontier(start, available_moves, forbid_turn180)

    bfs_log(f"  [BFS] States explored: {expanded} | Reachable frontiers: {len(found)}")
    for state in found:
        bfs_log(f"    - frontier ({state[0]}, {state[1]}) at {dist[state]} action(s)")

    reachable = {(s[0], s[1]) for s in found}
    unreachable = sorted(frontier_cells - reachable)
    if unreachable:
        bfs_log(f"  [BFS] UNREACHABLE frontiers with current map: {unreachable}")

    if not found:
        bfs_log("  [BFS] No reachable frontier -> no path found.")
        return None

    best = found[0]
    steps = reconstruct_actions(parent, best)

    # Print path + compute map overlay
    overlay = {}
    chain = f"({grid_x}, {grid_y})"
    previous_state = start
    for action, state in steps:
        chain += f" --{action}--> ({state[0]}, {state[1]})"
        result = apply_virtual_move(previous_state[0], previous_state[1], previous_state[2], action)
        if result is not None and result[3] is not None:
            overlay[result[3]] = "*"
        overlay[(state[0], state[1])] = "*"
        previous_state = state
    overlay[(best[0], best[1])] = "X"

    bfs_log(f"  [BFS] CHOSEN TARGET: ({best[0]}, {best[1]}) at {dist[best]} action(s)")
    bfs_log(f"  [BFS] Path: {chain}")
    bfs_log(f"  [BFS] Actions: {[a for a, _ in steps]}")
    if DEBUG and DEBUG_BFS:
        print("  [BFS] Map with path ('*' = path, 'X' = target):")
        print(render_map(overlay))

    return steps[0][0]

def register_link(mid, cell):
    links = junction_links.setdefault(mid, set())
    if cell not in links:
        links.add(cell)
        state_action_attempts.clear()
    blocked_cells.discard(mid)
    blocked_cells.discard(cell)


def record_branch_information(available_moves):
    global start_junction
    current = (grid_x, grid_y)
    state = (*current, grid_heading)
    mid = step_from_heading(*current, grid_heading)
    if not available_moves:
        empty_scan_states.add(state)
        if current in junction_links.get(mid, set()) and len(junction_links[mid]) > 1:
            scan_conflicts.add(state)
        debug_print(f"[MAP] No branch in this orientation {state}; no permanent blockage")
        return
    empty_scan_states.discard(state)
    scan_conflicts.discard(state)
    # A positive observation overrides a former negative observation.
    midpoint_markers.add(mid)
    if start_junction is None:
        start_junction = mid
    register_link(mid, current)
    if grid_map.get(current, 0) >= 999:
        grid_map[current] = 1
    for action in ("LEFT", "STRAIGHT", "RIGHT"):
        cell = get_branch_probe_coord(*current, grid_heading, action)
        if action in available_moves:
            register_link(mid, cell)
            if grid_map.get(cell, 0) >= 999:
                grid_map[cell] = 1
                debug_print(f"[MAP] Reopened former false dead end {cell}")
            if cell not in grid_map and cell != (0, 0) and cell not in frontier_cells:
                frontier_cells.add(cell)
                state_action_attempts.clear()
        elif not is_walkable_node(cell) and cell not in midpoint_markers:
            blocked_cells.add(cell)
    # Never delete a known frontier or mark it visited on a negative scan.
    blocked_cells.difference_update(midpoint_markers | frontier_cells | set(grid_map) | {(0, 0)})

def recenter_on_line(speed=MAX_SPEED * 0.5):
    """
    Adjusts motor speeds based on the 3 ground sensors
    to keep the black line centered under the robot.
    """
    val_left = gs_left.getValue()
    val_center = gs_center.getValue()
    val_right = gs_right.getValue()

    is_left_black = val_left < GROUND_BLACK_THRESHOLD
    is_center_black = val_center < GROUND_BLACK_THRESHOLD
    is_right_black = val_right < GROUND_BLACK_THRESHOLD

    # If the line deviates to the left (only the left sensor sees black)
    if is_left_black and not is_center_black:
        left_speed = speed * 0.2
        right_speed = speed * 0.8
    # If the line deviates to the right (only the right sensor sees black)
    elif is_right_black and not is_center_black:
        left_speed = speed * 0.8
        right_speed = speed * 0.2
    # If the center sensor is on the line (well centered)
    elif is_center_black:
        left_speed = speed * 0.6
        right_speed = speed * 0.6
    # If no sensor sees the line
    else:
        left_speed = speed * 0.5
        right_speed = speed * 0.5

    return left_speed, right_speed


def is_between_two_midpoints(x, y):
    """Checks if cell (x, y) lies directly between two [o] junctions (horizontally or vertically)."""
    horizontal = ((x - 1, y) in midpoint_markers) and ((x + 1, y) in midpoint_markers)
    vertical = ((x, y - 1) in midpoint_markers) and ((x, y + 1) in midpoint_markers)
    return horizontal or vertical

def render_map(overlay=None):
    """Displays a compact ASCII map around the robot.
    overlay: optional dict {(x, y): character} drawn over the map (e.g., BFS path)."""
    # Show the robot and detected junctions even before the first visited cell.
    half_window = 6
    all_known = set(grid_map.keys()) | blocked_cells | midpoint_markers | frontier_cells | {(grid_x, grid_y)}
    xs = [x for x, y in all_known]
    ys = [y for x, y in all_known]

    min_x = min(xs) - half_window
    max_x = max(xs) + half_window
    min_y = min(ys) - half_window
    max_y = max(ys) + half_window

    heading_symbols = {0: "^", 1: ">", 2: "v", 3: "<"}
    display_heading = grid_heading
    lines = []

    for y in range(max_y, min_y - 1, -1):
        row = []
        for x in range(min_x, max_x + 1):
            if (x, y) == (grid_x, grid_y):
                row.append(heading_symbols.get(display_heading, "R"))
            elif overlay and (x, y) in overlay:
                row.append(overlay[(x, y)])
            elif (x, y) in midpoint_markers:
                # Keep the junction visible, even if this cell also has a visit score.
                row.append("o")
            elif (x, y) in grid_map:
                value = grid_map[(x, y)]
                if value >= 999:
                    row.append("#")
                elif value > 0:
                    row.append(str(min(value, 9)))
                else:
                    row.append(".")
            elif (x, y) in frontier_cells:
                row.append(FRONTIER_SYMBOL)
            elif (x, y) in blocked_cells:
                row.append(" ")
            else:
                row.append(UNEXPLORED_SYMBOL)
        lines.append(" ".join(row))

    return "\n" + "\n".join(lines)

# =============================================================
# PATH EXPORT (only '-' and '|')
# =============================================================

def is_floor_cell(x, y):
    """True if cell (x, y) is a corridor: visited, midpoint, frontier, or robot position."""
    return ((x, y) in grid_map
            or (x, y) in midpoint_markers
            or (x, y) in frontier_cells
            or (x, y) == (grid_x, grid_y))

def render_export_map():
    """Draws the PATH in '-' and '|' format: 1 character per logical cell.

      - '-' : path cell connected horizontally (corridor to the left or right)
      - '|' : path cell connected vertically (corridor above or below)
      - space : no path (wall, blocked cell, or unknown 'u')
    The path = visited cells (1..9, #), midpoints 'o', frontiers '?',
    and robot position.
    """
    all_known = set(grid_map.keys()) | midpoint_markers | frontier_cells | {(grid_x, grid_y)}
    if not all_known:
        return "Empty map"

    xs = [x for x, y in all_known]
    ys = [y for x, y in all_known]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    lines = []
    for y in range(max_y, min_y - 1, -1):
        row = []
        for x in range(min_x, max_x + 1):
            if not is_floor_cell(x, y):
                row.append(" ")   # No path here
                continue
            if is_floor_cell(x - 1, y) or is_floor_cell(x + 1, y):
                row.append("-")   # Horizontal path segment
            elif is_floor_cell(x, y - 1) or is_floor_cell(x, y + 1):
                row.append("|")   # Vertical path segment
            else:
                row.append("-")   # Isolated cell (e.g., starting point)
        lines.append(" ".join(row))

    return "\n" + "\n".join(lines)

# -------------------------------------------------------------
# MAP FILE (mapping.out format)
# -------------------------------------------------------------
MAPPING_FILENAME = "maze.out"
MAPPING_ROWS = 21      # File rows
MAPPING_COLS = 49      # File columns (start 'I' is in the center: column 24, row 10)

def render_mapping_grid():
    """Builds the map in mapping.out format (MAPPING_ROWS x MAPPING_COLS).

      - 'I' : start, at the center of the grid (= first [o] junction)
      - '-' : horizontal link between two neighboring junctions (odd column, even row)
      - '|' : vertical link between two neighboring junctions (even column, odd row)
      - ' ' : everything else (junctions themselves, walls, unknown)

    The [o] junctions are spaced 2 logical cells apart: the link is the cell located
    between the two. Returns (lines, num_out_of_grid_links, num_inconsistent_links).
    """
    grid = [[" "] * MAPPING_COLS for _ in range(MAPPING_ROWS)]
    center_col, center_row = MAPPING_COLS // 2, MAPPING_ROWS // 2
    out_of_grid = 0
    inconsistent = 0

    if start_junction is not None:
        sx, sy = start_junction
        # (0,0) is never in grid_map: test it separately (case of an exit behind start)
        for (x, y) in set(grid_map) | {(0, 0)}:
            if (x, y) in junction_links.get((x - 1, y), set()) and (x, y) in junction_links.get((x + 1, y), set()):
                symbol = "-"
            elif (x, y) in junction_links.get((x, y - 1), set()) and (x, y) in junction_links.get((x, y + 1), set()):
                symbol = "|"
            else:
                continue   # Not a link between two junctions

            col = center_col + (x - sx)
            row = center_row - (y - sy)   # logical y goes up, file rows go down
            if not (0 <= col < MAPPING_COLS and 0 <= row < MAPPING_ROWS):
                out_of_grid += 1
                continue

            # Consistency check: '-' => odd column / even row, '|' => the opposite
            col_odd = (col - center_col) % 2 == 1
            row_odd = (row - center_row) % 2 == 1
            if (symbol == "-" and not (col_odd and not row_odd)) or (symbol == "|" and not (row_odd and not col_odd)):
                inconsistent += 1
            grid[row][col] = symbol

    grid[center_row][center_col] = "I"
    return ["".join(row) for row in grid], out_of_grid, inconsistent

def export_map_to_txt(filename=MAPPING_FILENAME):
    """Exports the map in mapping.out format: 21 rows of 49 characters ('I', '-', '|', spaces)."""
    lines, out_of_grid, inconsistent = render_mapping_grid()
    try:
        # newline="\n": same line ending on Windows, Linux, and macOS
        with open(filename, "w", encoding="utf-8", newline="\n") as file:
            file.write("\n".join(lines) + "\n")
        debug_print(f"[EXPORT] Map written to '{os.path.abspath(filename)}' ({len(lines)} rows x {MAPPING_COLS} columns)")
        return_ok = True
    except OSError as error:
        print(f"[EXPORT] Unable to write '{filename}': {error}")
        return_ok = False
    if out_of_grid:
        debug_print(f"[EXPORT] WARNING: {out_of_grid} link(s) outside the {MAPPING_ROWS}x{MAPPING_COLS} grid (ignored)")
    if inconsistent:
        debug_print(f"[EXPORT] WARNING: {inconsistent} link(s) at an inconsistent position (parity) -> check logical map")
    return return_ok and not out_of_grid and not inconsistent


def move_on_grid(action):
    """Commit the logical pose only after a successful physical movement."""
    global grid_x, grid_y, grid_heading
    if action == "TURN180":
        grid_heading = (grid_heading + 2) % 4
        return  # A U-turn neither visits a new cell nor discovers a junction.
    mid = step_from_heading(grid_x, grid_y, grid_heading)
    register_link(mid, (grid_x, grid_y))
    grid_heading = (grid_heading + {"STRAIGHT": 0, "LEFT": -1, "RIGHT": 1}[action]) % 4
    grid_x, grid_y = step_from_heading(*mid, grid_heading)
    cell = (grid_x, grid_y)
    register_link(mid, cell)
    if cell in frontier_cells or (cell not in grid_map and cell != (0, 0)):
        state_action_attempts.clear()
    frontier_cells.discard(cell)
    if cell != (0, 0):
        grid_map[cell] = min(grid_map.get(cell, 0), 998) + 1
        if grid_map[cell] >= 999:
            grid_map[cell] = 998
    mark_lateral_corridor_walls(grid_x, grid_y, grid_heading)
    blocked_cells.difference_update(midpoint_markers | frontier_cells | set(grid_map) | {(0, 0)})

def log_step_status(action_name="", details=""):
    if not DEBUG:
        return
    display_heading = grid_heading
    orientations = {0: "North", 1: "East", 2: "South", 3: "West"}
    print(f"\n" + "-" * 70)
    print(f"[STEP #{step_counter:04d}] Action: {action_name}")
    print(f"  Logical Position  : Cell ({grid_x}, {grid_y}) | Facing: {orientations[display_heading]}")

    map_boundary = action_name in ("Decision making", "Scan complete", "Movement complete", "Mapping complete", "Movement failed")
    if DEBUG_MAP_EVERY_STEP or map_boundary:
        print("  Virtual map:")
        print(render_map())
        if DEBUG_EXPORT_MAP and map_boundary:
            print("  Path map ('-' horizontal, '|' vertical):")
            print(render_export_map())
        print(f"  Legend            : ^ > v <=robot heading, o=junction, .=already seen, #=dead end, {FRONTIER_SYMBOL}=unexplored(frontier), {UNEXPLORED_SYMBOL}=unknown, 1..9=visits")
        print(f"  Map (grid_map)    : {grid_map}")
        print(f"  Frontiers         : {sorted(frontier_cells)}")
        print(f"  Junctions         : {sorted(midpoint_markers)}")
        print(f"  Blocked cells     : {sorted(blocked_cells)}")
        print(f"  Path history      : {path_history}")
        print(f"  Empty scan poses  : {sorted(empty_scan_states)}")
        print(f"  Scan conflicts    : {sorted(scan_conflicts)}")
    print(f"  Orientation       : logical heading={grid_heading} (no physical heading sensor)")
    if action_name in ("goStraight", "goLeft", "goRight", "turn180", "POST_TURN", "Movement failed"):
        print("  Position note     : map shows last confirmed logical pose, not a measured physical position")
    if details: print(f"  Details           : {details}")
    print("-" * 70)


# -------------------------------------------------------------
# CAMERA IMAGE ANALYSIS
# -------------------------------------------------------------
def analyze_borders(image, width, height):
    """Returns a list of physically open directions with RGB debug info."""
    center_x = int(width / 2)
    scan_rows = [16, 19, 20, 21, 22, 23, 24, 25]   # Multi-scan: 20 then 21, 22, 23 if not detected

    debug_print("\n" + "=" * 70)
    debug_print(f"=== CAMERA ANALYSIS | Current Cell: ({grid_x}, {grid_y}) ===")
    debug_print("=" * 70)

    left_vals, right_vals, straight_vals = [], [], []

    def scan_row(x_range, y):
        """Scans a horizontal row. Returns (detected, max_rgb_values)."""
        detected, vals = True, []
        for x in x_range:
            if 0 <= x < width and 0 <= y < height:
                r = camera.imageGetRed(image, width, x, y)
                g = camera.imageGetGreen(image, width, x, y)
                b = camera.imageGetBlue(image, width, x, y)
                max_rgb = max(r, g, b)
                vals.append(max_rgb)
                if max_rgb > BLACK_RGB_THRESHOLD:
                    detected = False
                    break
        return detected, vals

    # --- LEFT Scan (multi-row) ---
    left_detected, left_debug = False, []
    for y in scan_rows:
        row_detected, row_vals = scan_row(range(11, 0, -1), y)
        left_vals.extend(row_vals)
        left_debug.append(f"y={y}:{'OPEN' if row_detected else 'closed'}")
        if row_detected:
            left_detected = True   # A single black row is enough
            break                  # No need to scan further

    # --- RIGHT Scan (multi-row) ---
    right_detected, right_debug = False, []
    for y in scan_rows:
        row_detected, row_vals = scan_row(range(21, 31), y)
        right_vals.extend(row_vals)
        right_debug.append(f"y={y}:{'OPEN' if row_detected else 'closed'}")
        if row_detected:
            right_detected = True
            break

    # --- STRAIGHT Scan (multi-column: at least 1 valid column is enough) ---
    straight_detected = False

    for x in range(center_x - 6, center_x + 6):
        column_is_black = True
        for y in range(13, 6, -1):
            if 0 <= x < width and 0 <= y < height:
                r = camera.imageGetRed(image, width, x, y)
                g = camera.imageGetGreen(image, width, x, y)
                b = camera.imageGetBlue(image, width, x, y)
                max_rgb = max(r, g, b)
                straight_vals.append(max_rgb)
                if max_rgb > BLACK_RGB_THRESHOLD:
                    column_is_black = False
                    break

        # If at least one vertical column is completely black, the straight path is validated
        if column_is_black:
            straight_detected = True
            break

    available_moves = []
    if straight_detected: available_moves.append("STRAIGHT")
    if left_detected: available_moves.append("LEFT")
    if right_detected: available_moves.append("RIGHT")

    # --- DEBUG OUTPUT ---
    debug_print(f"  [CAMERA DEBUG] Black detection threshold: Must be <= {BLACK_RGB_THRESHOLD}")
    debug_print(f"    - LEFT     : scanned rows [{', '.join(left_debug)}] | "
                f"Max RGB = {max(left_vals) if left_vals else 'N/A'} -> "
                f"{'OPEN' if left_detected else 'CLOSED (Wall detected)'}")
    debug_print(f"    - STRAIGHT : Max scanned = {max(straight_vals) if straight_vals else 'N/A'} -> "
                f"{'OPEN' if straight_detected else 'CLOSED (Wall detected)'}")
    debug_print(f"    - RIGHT    : scanned rows [{', '.join(right_debug)}] | "
                f"Max RGB = {max(right_vals) if right_vals else 'N/A'} -> "
                f"{'OPEN' if right_detected else 'CLOSED (Wall detected)'}")

    return available_moves


# -------------------------------------------------------------
# CONTINUOUS PHYSICAL MOVEMENT FUNCTIONS
# -------------------------------------------------------------
def encoder_log(message):
    if DEBUG and DEBUG_ENCODERS:
        print(message)


def set_wheel_speeds(left, right):
    left_motor.setVelocity(left)
    right_motor.setVelocity(right)


def motion_step():
    global step_counter
    if robot.step(timestep) == -1:
        return False
    step_counter += 1
    return True


def stop_and_settle():
    set_wheel_speeds(0.0, 0.0)
    for _ in range(SETTLE_STEPS):
        if not motion_step():
            return False
    return True


def read_encoders():
    return left_encoder.getValue(), right_encoder.getValue()


def encoder_delta(start, current):
    dl = current[0] - start[0]
    dr = current[1] - start[1]
    return dl, dr, (dl + dr) / 2.0


def should_disable_ground_correction(chosen_move, available_moves, traveled, target):
    """True only inside the tunable encoder window of a lateral junction."""
    return (chosen_move == "STRAIGHT"
            and any(move in available_moves for move in ("LEFT", "RIGHT"))
            and JUNCTION_GROUND_OFF_START <= traveled / target < JUNCTION_GROUND_OFF_END)


def goStraight(target=DEFAULT_STRAIGHT_ENCODER, speed=MAX_SPEED, label="STRAIGHT",
               use_ground_correction=True, lateral_branches=()):
    """One straight action, with optional ground correction and a new encoder origin."""
    if target <= 0 or speed <= 0:
        raise ValueError("Straight target and speed must be positive")
    if not 0 <= JUNCTION_GROUND_OFF_START < JUNCTION_GROUND_OFF_END <= 1:
        raise ValueError("Invalid junction ground correction window")
    start = read_encoders()
    alignment_reference = 0.0
    previous_junction_window = None
    max_steps = max(1, int(STRAIGHT_TIMEOUT_SECONDS * 1000 / timestep))
    encoder_log(f"[ENC START] {label} | cell=({grid_x},{grid_y}) | "
                f"target={target:.4f} rad | L0={start[0]:.4f} R0={start[1]:.4f} | "
                f"Ground correction={'ON (junction window applies)' if use_ground_correction and lateral_branches else 'ON' if use_ground_correction else 'OFF'}")

    for n in range(1, max_steps + 1):
        dl, dr, traveled = encoder_delta(start, read_encoders())
        remaining = target - traveled
        if remaining <= 0:
            if not stop_and_settle():
                return False
            dl, dr, actual = encoder_delta(start, read_encoders())
            encoder_log(f"[ENC END] {label} | target={target:.4f} rad | "
                        f"L={dl:.4f} R={dr:.4f} mean={actual:.4f} | "
                        f"overshoot={actual-target:+.4f} rad | L-R={dl-dr:+.4f} rad")
            return True

        v_left, v_center, v_right = (gs_left.getValue(), gs_center.getValue(), gs_right.getValue())
        is_left_black = v_left < GROUND_BLACK_THRESHOLD
        is_center_black = v_center < GROUND_BLACK_THRESHOLD
        is_right_black = v_right < GROUND_BLACK_THRESHOLD
        # Slow down near the end to reduce quantization and stopping overshoot.
        base = min(speed, max(MIN_STRAIGHT_SPEED, speed * remaining / SLOWDOWN_ENCODER_RAD))

        # Outside the junction window, both ground corrections are available.
        # Inside it, ignore only the side(s) where the camera detected a branch.
        junction_window = should_disable_ground_correction(
            "STRAIGHT", lateral_branches, traveled, target)
        if lateral_branches and junction_window != previous_junction_window:
            debug_print(f"[JUNCTION] progress={traveled:.4f}/{target:.4f} rad "
                        f"({100*traveled/target:.1f}%) | "
                        f"{'Ground correction MASKED for ' + str(list(lateral_branches)) if junction_window else 'Ground correction ON (both sides)'}")
        previous_junction_window = junction_window
        allow_left = use_ground_correction and not (junction_window and "LEFT" in lateral_branches)
        allow_right = use_ground_correction and not (junction_window and "RIGHT" in lateral_branches)
        ground_corrected = False
        if allow_left and is_left_black and not is_right_black:
            ground_corrected = True
            left_speed, right_speed = base * 0.5, base * 0.9
            correction_state = "RECENTERING LEFT"
        elif allow_right and is_right_black and not is_left_black:
            ground_corrected = True
            left_speed, right_speed = base * 0.9, base * 0.5
            correction_state = "RECENTERING RIGHT"
        else:
            # Maintain the relative wheel alignment after the latest ground correction.
            error = (dl - dr) - alignment_reference
            correction = max(-base * 0.4, min(base * 0.4, ENCODER_HEADING_KP * error))
            left_speed = base - max(0.0, correction)
            right_speed = base + min(0.0, correction)
            if not use_ground_correction:
                correction_state = "GROUND CORRECTION OFF / ENCODER ALIGNMENT"
            elif junction_window:
                correction_state = f"JUNCTION: GROUND CORRECTION MASKED {list(lateral_branches)} / ENCODER ALIGNMENT"
            else:
                correction_state = "PERFECTLY CENTERED" if is_center_black and not (is_left_black or is_right_black) else "ENCODER ALIGNMENT"

        set_wheel_speeds(left_speed, right_speed)
        debug_print(f"  [GROUND SENSORS DEBUG] GS [L:{v_left:.0f} {'[BLACK]' if is_left_black else '[WHITE]'} | "
                    f"C:{v_center:.0f} {'[BLACK]' if is_center_black else '[WHITE]'} | "
                    f"R:{v_right:.0f} {'[BLACK]' if is_right_black else '[WHITE]'}] -> Status: {correction_state}")
        log_step_status("POST_TURN" if label == "POST_TURN" else "goStraight", f"{label} | Traveled: {traveled:.4f} / {target:.4f} rad | "
                        f"Remaining: {remaining:.4f} rad | L={dl:.4f} R={dr:.4f} | "
                        f"L-R={dl-dr:+.4f} rad | {correction_state} | "
                        f"Motor speeds L={left_speed:.3f} R={right_speed:.3f} rad/s")
        if DEBUG and DEBUG_ENCODERS and DEBUG_ENCODER_EVERY_N_STEPS > 0 and n % DEBUG_ENCODER_EVERY_N_STEPS == 0:
            encoder_log(f"[ENC RUN] {label} | L={dl:.4f} R={dr:.4f} mean={traveled:.4f} "
                        f"remaining={remaining:.4f} | {correction_state}")
        if not motion_step():
            return False
        if ground_corrected:
            # Only update the reference after an actual ground correction.
            # A lateral branch must not reset encoder alignment.
            dl, dr, _ = encoder_delta(start, read_encoders())
            alignment_reference = dl - dr

    # Include the last simulation step before declaring a timeout.
    dl, dr, traveled = encoder_delta(start, read_encoders())
    if traveled >= target:
        if not stop_and_settle():
            return False
        dl, dr, actual = encoder_delta(start, read_encoders())
        encoder_log(f"[ENC END] {label} | target={target:.4f} rad | L={dl:.4f} R={dr:.4f} "
                    f"mean={actual:.4f} | overshoot={actual-target:+.4f} rad | L-R={dl-dr:+.4f} rad")
        return True
    stop_and_settle()
    print(f"[ENC ERROR] {label}: timeout, only {traveled:.4f}/{target:.4f} rad. Exploration stopped.")
    return False


def post_turn_straight(speed=MAX_SPEED):
    """Encoder-controlled straight exit, with optional ground correction."""
    if not math.isfinite(POST_TURN_ENCODER) or POST_TURN_ENCODER < 0:
        raise ValueError("POST_TURN_ENCODER must be finite and nonnegative")
    if POST_TURN_ENCODER == 0:
        debug_print("[POST_TURN] Skipped (zero encoder target)")
        return True
    debug_print(f"[POST_TURN] target={POST_TURN_ENCODER:.5f} rad | "
                f"GROUND CORRECTION {'ON' if POST_TURN_GROUND_CORRECTION else 'OFF'}")
    # Fresh encoder origin, no lateral junction masking. goStraight stops and settles.
    return goStraight(target=POST_TURN_ENCODER, speed=speed, label="POST_TURN",
                      use_ground_correction=POST_TURN_GROUND_CORRECTION,
                      lateral_branches=())


def encoder_turn(name, targets, left_speed, right_speed):
    """Control each wheel to its own signed relative encoder target."""
    start = read_encoders()
    max_steps = max(1, int(TURN_TIMEOUT_SECONDS * 1000 / timestep))
    encoder_log(f"[TURN START] {name} | targets L={targets[0]:.5f} R={targets[1]:.5f} rad | Ground correction OFF")
    for n in range(max_steps + 1):
        dl, dr, _ = encoder_delta(start, read_encoders())
        progress = [value / target for value, target in zip((dl, dr), targets)]
        if not all(math.isfinite(v) for v in progress):
            stop_and_settle()
            print(f"[TURN ERROR] {name}: invalid encoder reading")
            return False
        if min(progress) >= 1.0:
            if not stop_and_settle():
                return False
            dl, dr, _ = encoder_delta(start, read_encoders())
            encoder_log(f"[TURN END] {name} | L={dl:.5f} R={dr:.5f} rad | "
                        f"errors L={dl-targets[0]:+.5f} R={dr-targets[1]:+.5f} rad | difference={dr-dl:.5f}")
            return True
        if n == max_steps:
            break
        # Keep the original arc ratio, slow both wheels near the target and
        # compensate for a wheel getting ahead. Stop each wheel at its target.
        common = min(1.0, max(TURN_MIN_SPEED_FACTOR, (1.0-min(progress))/TURN_SLOWDOWN_FRACTION))
        speeds = []
        for i, nominal in enumerate((left_speed, right_speed)):
            ahead = max(0.0, progress[i] - progress[1-i])
            factor = max(0.2, 1.0 - 4.0*ahead)
            speeds.append(0.0 if progress[i] >= 1.0 else nominal * common * factor)
        set_wheel_speeds(*speeds)
        log_step_status(name, f"Encoder turn | L={dl:.4f}/{targets[0]:.4f} R={dr:.4f}/{targets[1]:.4f} rad | Motor speeds L={speeds[0]:.3f} R={speeds[1]:.3f} | Ground correction OFF")
        if DEBUG and DEBUG_ENCODERS and DEBUG_ENCODER_EVERY_N_STEPS > 0 and n % DEBUG_ENCODER_EVERY_N_STEPS == 0:
            encoder_log(f"[TURN RUN] {name} | L={dl:.4f}/{targets[0]:.4f} R={dr:.4f}/{targets[1]:.4f}")
        if not motion_step():
            return False
    stop_and_settle()
    print(f"[TURN ERROR] {name}: timeout L={dl:.4f} R={dr:.4f}; targets={targets}")
    return False


def controlled_turn(name, targets, left_speed, right_speed, speed):
    if not encoder_turn(name, targets, left_speed, right_speed):
        return False
    return post_turn_straight(speed)


def goLeft(speed=MAX_SPEED):
    return controlled_turn("goLeft", LEFT_TURN_ENCODERS, speed * TURN_INNER_RATIO, speed, speed)


def goRight(speed=MAX_SPEED):
    return controlled_turn("goRight", RIGHT_TURN_ENCODERS, speed, speed * TURN_INNER_RATIO, speed)


def turn180(speed=MAX_SPEED):
    return controlled_turn("turn180", TURN180_ENCODERS, -speed * TURN180_SPEED_RATIO,
                           speed * TURN180_SPEED_RATIO, speed)

def run_encoder_calibration():
    """Manual measurement between two visually chosen equivalent cell positions."""
    keyboard = robot.getKeyboard()
    keyboard.enable(timestep)
    set_wheel_speeds(0.0, 0.0)
    if not motion_step():
        return
    start = None
    samples = []
    print("[CAL] Focus the Webots 3D view. W/S: forward/back 1 step; E/D: 5 steps.")
    print("[CAL] SPACE: mark start/end; R: reset measurements; Q: stop.")
    print("[CAL] Mark the same relative position in two consecutive cells, with the robot stopped.")
    previous_keys = set()
    while motion_step():
        keys = set()
        key = keyboard.getKey()
        while key != -1:
            keys.add(key)
            key = keyboard.getKey()
        pressed = keys - previous_keys
        previous_keys = keys
        if ord('Q') in pressed:
            break
        if ord('R') in pressed:
            start = None
            samples.clear()
            print("[CAL] Reset")
        if ord(' ') in pressed:
            current = read_encoders()
            if start is None:
                start = current
                print(f"[CAL START] L={start[0]:.5f} R={start[1]:.5f}")
            else:
                dl, dr, value = encoder_delta(start, current)
                if value > 0:
                    samples.append(value)
                    average = sum(samples) / len(samples)
                    print(f"[CAL CELL] L={dl:.5f} R={dr:.5f} mean={value:.5f} rad | L-R={dl-dr:+.5f}")
                    print(f"[CAL TUNE] DEFAULT_STRAIGHT_ENCODER = {average:.5f} "
                          f"(n={len(samples)}, min={min(samples):.5f}, max={max(samples):.5f})")
                else:
                    print("[CAL] Invalid sample: move forward from start to end.")
                start = current  # End of this cell is the start of the next one.
            continue
        for command, direction, steps in (('W', 1, 1), ('S', -1, 1), ('E', 1, 5), ('D', -1, 5)):
            if ord(command) in pressed:
                set_wheel_speeds(direction * CALIBRATION_SPEED, direction * CALIBRATION_SPEED)
                for _ in range(steps):
                    if not motion_step():
                        return
                if not stop_and_settle():
                    return
                current = read_encoders()
                if start is not None:
                    dl, dr, value = encoder_delta(start, current)
                    print(f"[CAL JOG] L={dl:.5f} R={dr:.5f} mean={value:.5f} rad")
                break
    set_wheel_speeds(0.0, 0.0)


# -------------------------------------------------------------
# MAIN LOOP: EXPLORATION ALGORITHM (TRÉMAUX)
# -------------------------------------------------------------
if CALIBRATION_MODE:
    run_encoder_calibration()
    raise SystemExit(0)

robot.step(timestep)

while robot.step(timestep) != -1:
    step_counter += 1

    # 1. Update current cell (cell (0,0) is ignored)
    frontier_cells.discard((grid_x, grid_y))
    if (grid_x, grid_y) != (0, 0) and (grid_x, grid_y) not in grid_map:
        grid_map[(grid_x, grid_y)] = 1
    # elif grid_map[(grid_x, grid_y)] < 999:
    #     grid_map[(grid_x, grid_y)] += 1

    log_step_status("Decision making", "Analyzing the next intersection")

    # 2. Confirm camera observations over several stationary frames.
    observed = set()
    for scan_index in range(CAMERA_SCAN_FRAMES):
        if scan_index and not motion_step():
            break
        observed.update(analyze_borders(camera.getImage(), camera.getWidth(), camera.getHeight()))
    available_moves = [m for m in ACTION_ORDER if m in observed]
    record_branch_information(available_moves)
    debug_print(f"  -> Physically open paths: {available_moves}")
    log_step_status("Scan complete", f"Available paths: {available_moves} | Frontiers: {len(frontier_cells)}")

    if not frontier_cells and (start_junction is None or scan_conflicts):
        set_wheel_speeds(0.0, 0.0)
        export_map_to_txt(MAPPING_FILENAME)
        print(f"[MAPPING INCOMPLETE] No remaining frontiers but camera/map conflict or no initial junction. Conflicts: {sorted(scan_conflicts)}. Robot stopped.")
        break
    if not frontier_cells:
        set_wheel_speeds(0.0, 0.0)
        saved = export_map_to_txt(MAPPING_FILENAME)
        log_step_status("Mapping complete", f"Final map: {os.path.abspath(MAPPING_FILENAME)}")
        print(f"[MAPPING COMPLETE] No known frontiers remain. Robot stopped. Export {'OK' if saved else 'ERROR / CHECK MAP'}: {os.path.abspath(MAPPING_FILENAME)}")
        break

    state = (grid_x, grid_y, grid_heading)
    recent_uturn = bool(path_history and path_history[-1] == "TURN180")
    candidates = [m for m in available_moves if state_action_attempts.get((state, m), 0) < MAX_STATE_ACTION_REPEATS]
    unvisited = [m for m in candidates if get_target_coord(*state, m) in frontier_cells]
    chosen_move = unvisited[0] if unvisited else None
    if chosen_move is None:
        chosen_move = plan_to_nearest_frontier(candidates)
        if chosen_move == "TURN180" and (recent_uturn or state_action_attempts.get((state, chosen_move), 0) >= MAX_STATE_ACTION_REPEATS):
            chosen_move = None
    if chosen_move is None:
        # Bounded recovery: follow an actually observed branch, even if visited.
        # No repeated in-place U-turns; no false claim that unreachable = finished.
        if candidates:
            chosen_move = min(candidates, key=lambda m: grid_map.get(get_target_coord(*state, m), 0))
            debug_print(f"[RECOVERY] BFS unavailable; trying observed branch {chosen_move}")
        elif not recent_uturn and state_action_attempts.get((state, "TURN180"), 0) < MAX_STATE_ACTION_REPEATS:
            chosen_move = "TURN180"
        else:
            set_wheel_speeds(0.0, 0.0)
            export_map_to_txt(MAPPING_FILENAME)
            print(f"[MAPPING INCOMPLETE] Robot stopped: no safe new action. Remaining frontiers: {sorted(frontier_cells)}. Partial map: {os.path.abspath(MAPPING_FILENAME)}")
            break
    state_action_attempts[(state, chosen_move)] = state_action_attempts.get((state, chosen_move), 0) + 1

    # 3. Validation and Recording
    debug_print(f"\n>>> FINAL DECISION: '{chosen_move}'")
    path_history.append(chosen_move)

    # 4. Execute physical movement; commit logical pose only after success.
    if chosen_move == "STRAIGHT":
        if is_first_movement:
            target = FIRST_STRAIGHT_ENCODER
            label = "FIRST_STRAIGHT"
        elif len(path_history) >= 2 and path_history[-2] == "STRAIGHT":
            target = DEFAULT_STRAIGHT_ENCODER
            label = "CONSECUTIVE_STRAIGHT"
        else:
            target = DEFAULT_STRAIGHT_ENCODER
            label = "STRAIGHT_AFTER_TURN"
        is_first_movement = False
        debug_print(f"  -> {label}: target = {target:.4f} rad")
        lateral_branches = [move for move in ("LEFT", "RIGHT") if move in available_moves]
        if lateral_branches:
            debug_print(f"[JUNCTION] STRAIGHT selected | Lateral branches: {lateral_branches} | "
                        f"Mask only from {target*JUNCTION_GROUND_OFF_START:.4f} to "
                        f"{target*JUNCTION_GROUND_OFF_END:.4f} rad; "
                        "ground correction ON outside this window")
        else:
            debug_print("[LINE FOLLOW] Ground correction ON for this cell")
        success = goStraight(target=target, label=label, lateral_branches=lateral_branches)
        if lateral_branches and success:
            debug_print("[JUNCTION] Crossing complete; ground correction available for next movement")
    elif chosen_move == "LEFT":
        is_first_movement = False
        success = goLeft()
    elif chosen_move == "RIGHT":
        is_first_movement = False
        success = goRight()
    else:  # TURN180
        is_first_movement = False
        success = turn180()

    if not success:
        set_wheel_speeds(0.0, 0.0)
        log_step_status("Movement failed", f"{chosen_move} interrupted; logical destination is not confirmed")
        export_map_to_txt(MAPPING_FILENAME)
        print("[MAPPING INCOMPLETE] Movement failed; robot stopped.")
        break
    move_on_grid(chosen_move)
    log_step_status("Movement complete", f"{chosen_move} completed | Estimated logical pose")
    export_map_to_txt(MAPPING_FILENAME)

# Keep zero motor commands applied even if the simulator remains running.
set_wheel_speeds(0.0, 0.0)
while robot.step(timestep) != -1:
    pass
