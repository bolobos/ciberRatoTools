"""Webots controller: Trémaux/BFS, encoder straight moves and turns.
The camera and ground sensors remain active. Mapping uses a logical heading.
"""

from collections import deque
from heapq import heappush, heappop
from itertools import count, permutations
from colorsys import rgb_to_hsv
import os
import math
import struct
import zlib
from controller import Robot

# -------------------------------------------------------------
# CONSTANTS & CONFIGURATION
# -------------------------------------------------------------
# Independent debug switches. The first return to checkpoint 0 belongs to mapping.
# All controller console output, including summaries and errors, follows its phase.
DEBUG_MAPPING = False    
DEBUG_PLANNING = False

# -------------------------------------------------------------
# BASIC ENCODER CALIBRATION: only these five movement values to tune.
# All values are relative wheel rotation in radians, not metres.
# -------------------------------------------------------------
FIRST_STRAIGHT_ENCODER = 4      # First mapping movement only.
DEFAULT_STRAIGHT_ENCODER = 7.50    # Normal full corridor movement.
RETURN_JUNCTION_ENCODER = 3.5    # Approach to the centre before a 90-degree turn.
TURN90_ENCODER = 2.23568           # Absolute wheel target for an in-place quarter turn.
POST_TURN_ENCODER = 0.87           # Short advance after a mapping/return U-turn only.

# Calculated automatically: do not tune these separately.
LEFT_TURN_ENCODERS = (-TURN90_ENCODER, TURN90_ENCODER)
RIGHT_TURN_ENCODERS = (TURN90_ENCODER, -TURN90_ENCODER)
TURN180_ENCODERS = (-2.0 * TURN90_ENCODER, 2.0 * TURN90_ENCODER)
# Quarter-turn departure is DEFAULT_STRAIGHT_ENCODER - RETURN_JUNCTION_ENCODER.

# Optional fine-tuning (only active when the current phase debug is True).
DEBUG_MAP_EVERY_STEP = True  # False: maps only at decision/scan/movement boundaries
DEBUG_ENCODERS = True        # Straight/turn tuning logs
DEBUG_ENCODER_EVERY_N_STEPS = 10  # 0 = only start/end summaries
DEBUG_BFS = True             # Detailed BFS logs
DEBUG_EXPORT_MAP = True      # Path map and final exported map in the console

# Manual calibration console output follows DEBUG_MAPPING.
CALIBRATION_MODE = False    # True: manual measurement instead of maze exploration
RETURN_TO_START = True      # Return to checkpoint 0 (start junction) in planning.out
RETURN_ON_INCOMPLETE = True  # Return also when exploration is exhausted, if pose is confirmed
RETURN_USE_MAPPED_SHORTCUTS = True  # Allow mapped links between already surveyed nodes
RETURN_VERIFY_SHORTCUTS = True  # Confirm any untraversed transition with the camera before moving

# Phase 2: preserve the map and export the closed tour separately.
PLAN_CHECKPOINT_TOUR = True
EXECUTE_CHECKPOINT_TOUR = True
TOUR_PATH_FILENAME = "planning.path"
# The tour visits the checkpoints actually recorded in planning.out (0 included).
# The saved path decides the direction; mapping camera scans trigger planned
# 90-degree turns during approach and verify straight traversals.
TOUR_VERIFY_CAMERA = False
MAPPING_TURN_SCAN_ROWS = (14,15,16,17,18,19,20,21,22, 23, 24, 25)  # Lateral rows during mapping and first return.
TOUR_TURN_SCAN_ROWS = (14,15,16,17,18,19,20,21, 22, 23, 24, 25)  # Lateral rows during checkpoint planning.
TOUR_CAMERA_RETRY_SCANS = 2
TOUR_SCAN_RECOVERY = True  # Bounded longitudinal probe only for a centred straight.
TOUR_SCAN_PROBE_ENCODER = 0.50
TOUR_SCAN_PROBE_INCREMENT = 0.25
TOUR_SCAN_PROBE_SPEED = 1.0
TOUR_DEPARTURE_GROUND_DELAY = 1.0  # Mask ground correction while leaving the node centre.
# Integer hundredths of relative costs, not seconds.
TOUR_COST_STRAIGHT = 100
TOUR_COST_TURN = 114
TOUR_COST_UTURN = 150
TOUR_COST_START_SPIN90 = 75  # Estimate: half an in-place 180-degree rotation.

# Checkpoint presence: ground reflectance. Identity: RGB during mapping only.
CHECKPOINT_COLOR_IDS = {"red": "0", "green": "1", "yellow": "2", "purple": "3",
                        "blue": "4", "orange": "5", "gray": "6"}
# Reflectance families overlap within each group; never use nearest scalar value.
CHECKPOINT_COLOR_FAMILIES = ((600.0, 630.0, ("1", "4")),
                             (750.0, 775.0, ("0",)),
                             (815.0, 842.0, ("2", "3", "5", "6")))
CHECKPOINT_RGB_ENABLED = True  # Classify RGB only for ground-confirmed checkpoints.
CHECKPOINT_RGB_NEAR_ROI = (0.25, 0.75, 0.50, 1.0)
CHECKPOINT_RGB_MAX_GROUND_FRAMES = 24
CHECKPOINT_RGB_LOOKBACK_FRAMES = 48  # Frames before ground confirmation, same motion/node.
CHECKPOINT_RGB_LOOKBACK_STRIDE = 2
CHECKPOINT_DEAD_END_RGB_FRAMES = 96  # Bounded raw frames, only for the confirmed terminal node.
CHECKPOINT_DEAD_END_RGB_TURN_START = 0.70  # Late arc: look towards outgoing corridor.
CHECKPOINT_DEAD_END_RGB_STRAIGHT_START = 0.60  # End of approach, after crossed junction.
CHECKPOINT_RGB_FALLBACK_ROI = (0.0, 1.0, 0.0, 1.0)
CHECKPOINT_RGB_DEBUG_IMAGES = True  # Also requires DEBUG_MAPPING; only for pending identities.
CHECKPOINT_RGB_DEBUG_DIR = "checkpoint_rgb_debug"
CHECKPOINT_RGB_MIN_PIXELS = 3
CHECKPOINT_RGB_MIN_FRAMES = 2
CHECKPOINT_RGB_MIN_SATURATION = 0.22
CHECKPOINT_RGB_MIN_VALUE = 0.25
CHECKPOINT_RGB_GRAY_CONTRAST = 14  # Initial RGB tuning; no measured RGB frames available.
CHECKPOINT_RGB_ROI = (0.25, 0.75, 0.44, 0.88)  # x_min,x_max,y_min,y_max as fractions
CHECKPOINTS_ENABLED = True
CHECKPOINT_WHITE_REFERENCE = (855.0, 855.0)
CHECKPOINT_WHITE_DELTA = 15.0
CHECKPOINT_WHITE_UPDATE_TOLERANCE = 10.0
CHECKPOINT_REFERENCE_ALPHA = 0.05
CHECKPOINT_MAX_SIDE_DIFFERENCE = 15.0
# Pooled reflectance bands from the supplied checkpoint samples, with margins.
CHECKPOINT_REFLECTANCE_BANDS = ((600.0, 630.0), (750.0, 775.0), (815.0, 842.0))
CHECKPOINT_MIN_DETECTIONS = 4
# A brief reflectance dip on white is not a checkpoint. Require a continuous
# coloured stretch measured by the wheels, not just a number of frames.
# 0.35 rad is about 7 mm at a 20 mm wheel radius (initial tuning).
CHECKPOINT_MIN_TRAVEL_ENCODER = 0.35
# A 90-degree turn is a distinct observation of its own junction. Do not
# create a checkpoint from POST_TURN alone: white floor can look grey there.
CHECKPOINT_TURN_ALLOW_CENTER_PAIR = True  # A black outer sensor may leave C + the other outer sensor on the patch.
CHECKPOINT_TURN_MIN_DETECTIONS = 5
CHECKPOINT_TURN_MIN_TRAVEL_ENCODER = 0.25
CHECKPOINT_TURN_MIN_PROGRESS = 0.15  # Entry: may still see previous node.
CHECKPOINT_TURN_MAX_PROGRESS = 0.85  # Exit: forward sensors may already see next node.
# Only evidence entirely inside the junction observation window is allowed
# to create a checkpoint at the junction being crossed. Same for both turns.
# Ground sensors sit ahead of the wheel axle. A 3 cm offset at a 2 cm wheel
# radius is about 1.5 wheel radians (initial calibration from the supplied log).
# With a 7.5 rad cell, the next node becomes the nearest sensor node at 6.0 rad.
CHECKPOINT_SENSOR_FORWARD_ENCODER = 1.50
# At a confirmed dead end the forward sensors can remain on the terminal
# node without a full straight/turn through it. Validate stationary samples
# separately, never attribute exit readings to the preceding junction.
CHECKPOINT_DEAD_END_SAMPLES = 5
CHECKPOINT_DEAD_END_MAX_FRAMES = 7
CHECKPOINT_DEAD_END_MAX_VARIATION = 15.0
CHECKPOINT_DEAD_END_MAX_DRIFT = 0.05  # wheel radians during stationary check
# Conservative fallback for a strongly contrasting patch at the end of arrival.
# Only usable after a confirmed dead-end scan, never at an ordinary corner.
CHECKPOINT_DEAD_END_ARRIVAL_WINDOW = 0.50
CHECKPOINT_DEAD_END_ARRIVAL_MIN_SPAN = 0.12
CHECKPOINT_DEAD_END_ARRIVAL_MAX_REMAINING = 0.10
CHECKPOINT_DEAD_END_ARRIVAL_MIN_DELTA = 100.0
CHECKPOINT_RELEASE_SAMPLES = 3
CHECKPOINT_REVISIT_RADIUS = 1  # Manhattan distance in logical map units; 0 = exact cell only
CHECKPOINT_START_REVISIT_RADIUS = 1  # Merge detections on either side of the starting junction

# Shared camera, encoder and ground logs follow the active phase.
_debug_phase = "MAPPING"


def debug_enabled():
    return DEBUG_PLANNING if _debug_phase == "PLANNING" else DEBUG_MAPPING


def debug_print(*args, **kwargs):
    if debug_enabled():
        print(*args, **kwargs)


def mapping_debug_print(*args, **kwargs):
    if DEBUG_MAPPING:
        print(*args, **kwargs)


def planning_debug_print(*args, **kwargs):
    if DEBUG_PLANNING:
        print(*args, **kwargs)

robot = Robot()
timestep = int(robot.getBasicTimeStep())

MAX_SPEED = 6.28
BLACK_RGB_THRESHOLD = 120
UNEXPLORED_SYMBOL = "u"   # Rest of the grid (completely unknown)
FRONTIER_SYMBOL = "?"     # Paths detected at junctions but not yet explored

# Initial map orientation: 0=North, 1=East, 2=South, 3=West.
INITIAL_GRID_HEADING = 1  # Assumes the original initial bearing was 0 degrees (East).

# Internal motion-control settings (not distance calibration).
TURN_TIMEOUT_SECONDS = 8.0
POST_TURN_GROUND_CORRECTION = True
TURN180_SPEED_RATIO = 0.5
CAMERA_SCAN_FRAMES = 3
MAX_STATE_ACTION_REPEATS = 2
SKIP_MAPPED_CONNECTIONS = True  # No compulsory traversal of links between surveyed nodes
PREFER_CURRENT_HEADING = True  # Equal corridor distance: forward, then fewer rotations

# Straight movement control / calibration.
ENCODER_HEADING_KP = 1.0
# Suppress ground correction only near a camera-detected lateral junction.
# Fractions of the current straight encoder target (initial estimates; tune in Webots).
JUNCTION_GROUND_OFF_START = 0.48
JUNCTION_GROUND_OFF_END = 0.62
TURN_APPROACH_GROUND_OFF_LAST = 0.50  # Mask both sides only over the final wheel radians before a quarter turn.
# Only used for a deliberate stop (final approach or centre reversal).
SLOWDOWN_ENCODER_RAD = 0.8
# Lower bound for the last encoder tick, not an approach-speed ramp.
MIN_STRAIGHT_SPEED = 1.0
STRAIGHT_TIMEOUT_SECONDS = 12.0
SETTLE_STEPS = 2
CALIBRATION_SPEED = 1.5

step_counter = 0
is_first_movement = True           # Flag to identify the first movement
path_history = []
first_straight_actual = FIRST_STRAIGHT_ENCODER
last_uturn_advance = 0.0

# =============================================================
# MAPPING VARIABLES (VIRTUAL MAP)
# =============================================================
grid_map = {}      # Dictionary {(x, y): visit_count}
blocked_cells = set()  # Cells known to be inaccessible (wall)
midpoint_markers = set()  # Midpoints indicating a junction/turn
frontier_cells = set()  # Corridors still requiring exploration
mapped_only_cells = set()  # Observed redundant links, not physically traversed
surveyed_junctions = set()  # Junctions with a positive camera scan
crossed_junctions = set()  # Junctions physically crossed successfully
junction_links = {}  # junction -> set of adjacent corridor cells positively observed
export_open_links = set()  # (junction, corridor) positively observed as an exit or driven out
empty_scan_states = set()  # (x,y,heading), not a permanent cell blacklist
scan_conflicts = set()  # Known junction ahead but camera currently sees no path
state_action_attempts = {}  # Anti-loop guard, reset on new map evidence
grid_x = 0         # Logical X position
grid_y = 0         # Logical Y position
grid_heading = INITIAL_GRID_HEADING
start_cell = (0, 0)  # Logical cell behind the start node, until the first movement is done
start_junction = None  # First [o] junction encountered = checkpoint 0 in planning.out
checkpoint_cells = {}  # Junction coordinates -> official color digit (0 = start)
checkpoint_candidates = {}  # Ground-confirmed nodes -> reflectance-compatible official IDs
checkpoint_rgb_evidence = {}  # Ground-confirmed node -> set of repeated RGB IDs
checkpoint_rgb_history = deque(maxlen=CHECKPOINT_RGB_LOOKBACK_FRAMES)
dead_end_rgb_history = deque(maxlen=CHECKPOINT_DEAD_END_RGB_FRAMES)
dead_end_rgb_target = None  # Predicted terminal junction of this action only.
checkpoint_rgb_debug_saved = set()
checkpoint_approach_node = None
checkpoint_approach_frames = []  # Raw images from the current forward scan, not classified yet.
checkpoint_identity_conflicts = set()  # Contradictory ground reflectance on a node
checkpoint_last_identity_status = None
white_reference_left, white_reference_right = CHECKPOINT_WHITE_REFERENCE
motion_checkpoint_samples = []  # confirmed events awaiting successful movement
dead_end_arrival_samples = []  # final approach evidence, consumed by next camera scan
dead_end_arrival_state = None  # confirmed arrival pose only
checkpoint_run = []  # consecutive (node, phase, encoder progress, step) samples
checkpoint_latched = False
checkpoint_white_run = 0
checkpoint_on_white = False
record_checkpoints = True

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
        if (sx, sy) in frontier_cells or (sx, sy) in mapped_only_cells:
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
# and TURN180 (in-place U-turn). In heading-priority mode, distance counts
# traversed junctions, while rotations are secondary tie-breakers.
ACTION_ORDER = ("STRAIGHT", "LEFT", "RIGHT", "TURN180")   # Exploration order = tie-breaking priority
HEADING_NAMES = {0: "North", 1: "East", 2: "South", 3: "West"}

def bfs_log(message):
    if debug_enabled() and DEBUG_BFS:
        debug_print(message)

def is_walkable_node(cell):
    # A corridor previously suspected of being a dead end is still traversable.
    # A mapped-only corridor is not an exploration goal, but is a valid
    # shortcut between already surveyed junctions. Keep it separate from
    # grid_map (physical visits) and frontier_cells (exploration goals).
    return (cell == start_cell or cell in grid_map or cell in frontier_cells
            or cell in mapped_only_cells or cell == (grid_x, grid_y))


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
    """Shortest exploration routes on oriented states.

    Heading mode ranks (corridor movements, initial rotation, total quarter
    turns, action count). A U-turn does not advance to another corridor.
    Legacy mode ranks action count only, retaining ACTION_ORDER for ties.
    Camera constraints at the start and frontier terminal states are preserved.
    """
    sx, sy, _ = start_state
    turn_cost = {"STRAIGHT": 0, "LEFT": 1, "RIGHT": 1, "TURN180": 2}
    serial = count()
    initial = (0, 0, 0, 0)
    queue = [(initial, next(serial), start_state)]
    costs = {start_state: initial}
    parent = {start_state: None}
    found = []
    expanded = 0

    while queue:
        cost, _, state = heappop(queue)
        if cost != costs[state]:
            continue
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
            next_state = result[:3]
            if PREFER_CURRENT_HEADING:
                new_cost = (cost[0] + int(action != "TURN180"),
                            turn_cost[action] if state == start_state else cost[1],
                            cost[2] + turn_cost[action], cost[3] + 1)
            else:
                new_cost = (cost[0] + 1, 0, 0, 0)
            if next_state in costs and costs[next_state] <= new_cost:
                continue
            costs[next_state] = new_cost
            parent[next_state] = (state, action)
            heappush(queue, (new_cost, next(serial), next_state))

    dist = {state: cost[0] for state, cost in costs.items()}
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
    distance_unit = "corridor movement(s)" if PREFER_CURRENT_HEADING else "action(s)"
    for state in found:
        bfs_log(f"    - frontier ({state[0]}, {state[1]}) at {dist[state]} {distance_unit}")

    reachable = {(s[0], s[1]) for s in found}
    unreachable = sorted(frontier_cells - reachable)
    if unreachable:
        bfs_log(f"  [BFS] UNREACHABLE frontiers with current map: {unreachable}")

    if not found:
        bfs_log("  [BFS] No reachable frontier -> no path found.")
        return None

    best = found[0]
    steps = reconstruct_actions(parent, best)
    if PREFER_CURRENT_HEADING and debug_enabled() and DEBUG_BFS:
        # Show competing shortest routes, including their first action.
        for candidate in found:
            if dist[candidate] != dist[best]:
                break
            route = reconstruct_actions(parent, candidate)
            rotations = sum(2 if a == "TURN180" else int(a != "STRAIGHT") for a, _ in route)
            bfs_log(f"  [HEADING PRIORITY] target={candidate[:2]} | distance={dist[candidate]} "
                    f"| first={route[0][0]} | quarter_turns={rotations}"
                    f"{' | SELECTED' if candidate == best else ''}")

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

    bfs_log(f"  [BFS] CHOSEN TARGET: ({best[0]}, {best[1]}) at {dist[best]} {distance_unit}")
    bfs_log(f"  [BFS] Path: {chain}")
    bfs_log(f"  [BFS] Actions: {[a for a, _ in steps]}")
    shortcuts = sorted({state[:2] for action, state in steps
                        if action != "TURN180" and state[:2] in mapped_only_cells})
    if shortcuts:
        bfs_log(f"  [BFS SHORTCUT] Using mapped, not yet driven corridors: {shortcuts}")
    if debug_enabled() and DEBUG_BFS:
        debug_print("  [BFS] Map with path ('*' = path, 'X' = target):")
        debug_print(render_map(overlay))

    return steps[0][0]

def register_link(mid, cell):
    links = junction_links.setdefault(mid, set())
    if cell not in links:
        links.add(cell)
        state_action_attempts.clear()
    blocked_cells.discard(mid)
    blocked_cells.discard(cell)


def skip_redundant_connections(current_junction=None):
    """Keep positively observed links but remove redundant exploration goals.

    Both ends must have been surveyed. The far end must already have been
    physically crossed, and the near end must be crossed or the current scan.
    Never create a visit count or a traversed link from a camera observation.
    """
    if not SKIP_MAPPED_CONNECTIONS:
        return
    for mid, corridor in sorted(export_open_links):
        if corridor not in frontier_cells:
            continue
        dx, dy = corridor[0] - mid[0], corridor[1] - mid[1]
        if abs(dx) + abs(dy) != 1:
            continue
        far = (corridor[0] + dx, corridor[1] + dy)
        if mid not in surveyed_junctions or far not in surveyed_junctions:
            continue
        both_crossed = mid in crossed_junctions and far in crossed_junctions
        local_closure = ((mid == current_junction and far in crossed_junctions)
                         or (far == current_junction and mid in crossed_junctions))
        if not (both_crossed or local_closure):
            continue
        frontier_cells.remove(corridor)
        mapped_only_cells.add(corridor)
        # An observed segment between these two surveyed endpoints is one
        # undirected connection. Register both incidences for the planner,
        # without inventing a physical visit or a traversed_junction_links entry.
        register_link(mid, corridor)
        register_link(far, corridor)
        blocked_cells.discard(corridor)
        debug_print(f"[MAP ONLY] {corridor} connects {mid} and {far}; "
                    "mapped, no compulsory visit; usable as BFS shortcut")


def needs_current_junction_visit(available_moves):
    """Do not skip the only physical inspection of a newly seen junction."""
    mid = step_from_heading(grid_x, grid_y, grid_heading)
    return (SKIP_MAPPED_CONNECTIONS and bool(available_moves)
            and mid in surveyed_junctions and mid not in crossed_junctions)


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
    surveyed_junctions.add(mid)
    if start_junction is None:
        start_junction = mid
        checkpoint_cells[mid] = "0"  # Reserve the starting checkpoint once.
        checkpoint_debug(f"START CHECKPOINT 0 | cell={mid}")
    register_link(mid, current)
    if grid_map.get(current, 0) >= 999:
        grid_map[current] = 1
    for action in ("LEFT", "STRAIGHT", "RIGHT"):
        cell = get_branch_probe_coord(*current, grid_heading, action)
        if action in available_moves:
            register_link(mid, cell)
            export_open_links.add((mid, cell))
            if grid_map.get(cell, 0) >= 999:
                grid_map[cell] = 1
                debug_print(f"[MAP] Reopened former false dead end {cell}")
            if (cell not in grid_map and cell != start_cell
                    and cell not in frontier_cells and cell not in mapped_only_cells):
                frontier_cells.add(cell)
                state_action_attempts.clear()
        elif not is_walkable_node(cell) and cell not in midpoint_markers and cell not in mapped_only_cells:
            blocked_cells.add(cell)
    # Only a positive observed connection between known nodes may be skipped.
    skip_redundant_connections(mid)
    blocked_cells.difference_update(midpoint_markers | frontier_cells | mapped_only_cells | set(grid_map) | {start_cell})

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
    all_known = set(grid_map.keys()) | blocked_cells | midpoint_markers | frontier_cells | mapped_only_cells | {(grid_x, grid_y)}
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
            elif (x, y) in mapped_only_cells:
                row.append("m")
            elif (x, y) in blocked_cells:
                row.append(" ")
            else:
                row.append(UNEXPLORED_SYMBOL)
        lines.append(" ".join(row))

    return "\n" + "\n".join(lines)

def checkpoint_debug(message):
    mapping_debug_print(f"[CHECKPOINT] {message}")


def detect_checkpoint_label(v_left, v_center, v_right, is_left_black, is_center_black, is_right_black, phase=""):
    """Return a boolean checkpoint signal; do not identify a color."""
    global white_reference_left, white_reference_right, checkpoint_on_white
    checkpoint_on_white = False
    if not CHECKPOINTS_ENABLED or not record_checkpoints:
        return False
    if not all(math.isfinite(v) for v in (v_left, v_center, v_right)):
        return False
    turning = phase in ("goLeft", "goRight")
    if is_left_black or is_right_black:
        # In a corner the black line sweeps across one outer sensor. The
        # centre and the other outer sensor can still see the same patch.
        # This exception is strictly limited to a 90-degree turn.
        if (not turning or not CHECKPOINT_TURN_ALLOW_CENTER_PAIR
                or is_center_black or is_left_black == is_right_black):
            return False
        outer, outer_ref = ((v_right, white_reference_right) if is_left_black
                            else (v_left, white_reference_left))
        center_ref = (white_reference_left + white_reference_right) / 2.0
        return (min(center_ref - v_center, outer_ref - outer) >= CHECKPOINT_WHITE_DELTA
                and abs(v_center - outer) <= CHECKPOINT_MAX_SIDE_DIFFERENCE
                and any(lo <= v_center <= hi and lo <= outer <= hi
                        for lo, hi in CHECKPOINT_REFLECTANCE_BANDS))
    # During an arc the centre sensor can leave the black line and see the
    # same patch as the outer sensors. Accept that geometry, but not a white
    # centre with two intermediate edge readings.
    if not is_center_black and not (turning and
            abs(v_center - v_left) <= CHECKPOINT_MAX_SIDE_DIFFERENCE and
            abs(v_center - v_right) <= CHECKPOINT_MAX_SIDE_DIFFERENCE):
        return False
    dl = white_reference_left - v_left
    dr = white_reference_right - v_right
    if abs(dl) <= CHECKPOINT_WHITE_UPDATE_TOLERANCE and abs(dr) <= CHECKPOINT_WHITE_UPDATE_TOLERANCE:
        checkpoint_on_white = True
        # Do not train the white reference on an arc or its short exit.
        if is_center_black and phase not in ("goLeft", "goRight", "turn180", "POST_TURN", "DEAD_END_SCAN"):
            white_reference_left += CHECKPOINT_REFERENCE_ALPHA * (v_left - white_reference_left)
            white_reference_right += CHECKPOINT_REFERENCE_ALPHA * (v_right - white_reference_right)
        return False
    return (min(dl, dr) >= CHECKPOINT_WHITE_DELTA
            and abs(v_left - v_right) <= CHECKPOINT_MAX_SIDE_DIFFERENCE
            and any(lo <= v_left <= hi and lo <= v_right <= hi
                    for lo, hi in CHECKPOINT_REFLECTANCE_BANDS))


def checkpoint_reflectance_ids(values):
    """Return all IDs compatible with the measured ground-sensor pair(s)."""
    values = tuple(values)
    if not values or not all(math.isfinite(v) for v in values):
        return frozenset()
    return frozenset(d for lo, hi, ids in CHECKPOINT_COLOR_FAMILIES
                     if lo <= min(values) and max(values) <= hi for d in ids)


def checkpoint_sample_values(l, c, r):
    # The presence detector has already accepted the sensor geometry. When
    # one lateral sensor is black, use the centre and the other outer sensor.
    if l < GROUND_BLACK_THRESHOLD:
        return (c, r)
    if r < GROUND_BLACK_THRESHOLD:
        return (l, c)
    return (l, r)


def rgb_checkpoint_pixel(r, g, b, relaxed=False):
    """Conservative HSV labels, leaving hue-boundary pixels unclassified."""
    h, sat, value = rgb_to_hsv(r/255.0, g/255.0, b/255.0)
    h *= 360.0
    # Extra tolerance for dark/cyan-blue patches in the blue/green family only.
    # Never infer the hue solely from the ground-sensor family.
    if relaxed and sat >= 0.16 and value >= 0.12 and max(r,g,b)-min(r,g,b) >= 12:
        if 180 <= h <= 265 and b > r + 10 and b >= g:
            return "4"
        if 75 <= h < 180 and g > r + 10 and g > b:
            return "1"
    if sat < CHECKPOINT_RGB_MIN_SATURATION or value < CHECKPOINT_RGB_MIN_VALUE:
        return None
    if h <= 10 or h >= 350:
        return "0"
    if 15 <= h <= 40:
        return "5"
    if 45 <= h <= 75:
        return "2"
    if 85 <= h <= 165:
        return "1"
    if 190 <= h <= 250:
        return "4"
    if 260 <= h <= 340:
        return "3"
    return None


def checkpoint_rgb_frame(image, width, height, roi=None, allowed=None, relaxed=False, diagnostics=None):
    """Identify a coherent color patch in the forward junction region.

    This is identity evidence only, never creates a checkpoint or a path.
    The ROI and HSV bounds need verification with real simulator RGB frames.
    """
    if not CHECKPOINT_RGB_ENABLED or not record_checkpoints or not image or width < 4 or height < 4:
        return None
    x0, x1, y0, y1 = CHECKPOINT_RGB_ROI if roi is None else roi
    pixels = {}
    neutral = []
    for y in range(height):
        for x in range(width):
            r = camera.imageGetRed(image, width, x, y)
            g = camera.imageGetGreen(image, width, x, y)
            b = camera.imageGetBlue(image, width, x, y)
            hi, lo = max(r,g,b), min(r,g,b)
            if hi >= 100 and hi-lo <= 12:
                neutral.append((r+g+b)/3.0)
            if int(width*x0) <= x < int(width*x1) and int(height*y0) <= y < int(height*y1):
                pixels[(x,y)] = (r,g,b)
    neutral.sort()
    white = neutral[int(0.90*(len(neutral)-1))] if neutral else None
    labels = {}
    for pos, (r,g,b) in pixels.items():
        digit = rgb_checkpoint_pixel(r,g,b, relaxed=relaxed)
        hi, lo = max(r,g,b), min(r,g,b)
        # Gray must be visibly darker than the neutral floor, not the black line.
        # Do not broaden gray to the entire scene: walls/shadows look gray.
        gray_roi = CHECKPOINT_RGB_ROI if roi is None or roi == CHECKPOINT_RGB_FALLBACK_ROI else roi
        gx0,gx1,gy0,gy1 = gray_roi
        gray_area = int(width*gx0) <= pos[0] < int(width*gx1) and int(height*gy0) <= pos[1] < int(height*gy1)
        if digit is None and gray_area and white is not None and hi-lo <= 12 and lo >= 125 and white-(r+g+b)/3.0 >= CHECKPOINT_RGB_GRAY_CONTRAST:
            digit = "6"
        if digit is not None:
            labels[pos] = digit
    # Count the largest 4-connected component of each label, rejecting speckle.
    components = {}
    while labels:
        pos, digit = labels.popitem()
        stack = [pos]
        count_pixels = 0
        while stack:
            x,y = stack.pop()
            count_pixels += 1
            for q in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if labels.get(q) == digit:
                    del labels[q]
                    stack.append(q)
        components[digit] = max(components.get(digit,0),count_pixels)
    if diagnostics is not None:
        diagnostics.update(components)
    # Apply ground compatibility before ranking; unrelated visible colors
    # must not hide a small, coherent compatible patch.
    strong = sorted(((n,d) for d,n in components.items()
                     if n >= CHECKPOINT_RGB_MIN_PIXELS and (allowed is None or d in allowed)), reverse=True)
    if not strong:
        return None
    # Prefer chromatic evidence over neutral shading, but require a dominant hue.
    chromatic = [item for item in strong if item[1] != "6"]
    ranked = chromatic or strong
    if len(ranked)>1 and ranked[0][0] < 2*ranked[1][0]:
        return None
    return ranked[0][1]


def checkpoint_camera_snapshot():
    """Copy the current camera frame without advancing simulation time."""
    if not CHECKPOINT_RGB_ENABLED or not record_checkpoints:
        return None
    image = camera.getImage()
    if not image:
        return None
    return (bytes(image), camera.getWidth(), camera.getHeight())


def remember_checkpoint_frame(cell, phase, traveled, target):
    """Keep raw frames of the current approach, not color classifications."""
    if not CHECKPOINT_RGB_ENABLED or not record_checkpoints:
        return
    if phase in ("goLeft", "goRight"):
        # ENTRY is before ground eligibility, but still sees the same junction.
        if target is None or traveled is None or traveled > target * CHECKPOINT_TURN_MAX_PROGRESS:
            return
        cell = step_from_heading(grid_x, grid_y, grid_heading)
    elif phase in ("POST_TURN", "turn180"):
        return
    if cell is None or step_counter % CHECKPOINT_RGB_LOOKBACK_STRIDE:
        return
    frame = checkpoint_camera_snapshot()
    if frame is not None:
        checkpoint_rgb_history.append((cell, phase, step_counter, traveled, frame))


def remember_dead_end_rgb_frame(phase, traveled, target):
    """Store late approach frames separately from ordinary junction evidence.

    At this point the endpoint need not be a dead end. Nothing is classified
    or registered until the next scan and the ground confirmation agree.
    """
    if (not record_checkpoints or not CHECKPOINT_RGB_ENABLED or dead_end_rgb_target is None
            or traveled is None or target is None or target <= 0
            or not math.isfinite(traveled) or step_counter % CHECKPOINT_RGB_LOOKBACK_STRIDE):
        return
    if phase in ("goLeft", "goRight"):
        if traveled / target < CHECKPOINT_DEAD_END_RGB_TURN_START:
            return
    elif phase == "POST_TURN":
        pass
    elif phase in ("STRAIGHT", "FIRST_STRAIGHT", "STRAIGHT_AFTER_TURN", "CONSECUTIVE_STRAIGHT"):
        if traveled / target < CHECKPOINT_DEAD_END_RGB_STRAIGHT_START:
            return
    else:
        return
    frame = checkpoint_camera_snapshot()
    if frame is not None:
        dead_end_rgb_history.append((dead_end_rgb_target, step_counter, frame))


def terminal_checkpoint_frames(position, ground_frames):
    """Merge distinct simulation steps; never borrow frames from other nodes."""
    frames = {step: frame for node, step, frame in dead_end_rgb_history
              if node == position and dead_end_arrival_state == (grid_x, grid_y, grid_heading)}
    frames.update((step, frame) for step, frame in ground_frames if frame is not None)
    mapping_debug_print(f"[CHECKPOINT DEAD END RGB] node={position} | approach_frames={sum(node == position for node, _, _ in dead_end_rgb_history)} | unique_frames={len(frames)}")
    return tuple(frame for _, frame in sorted(frames.items()))


def checkpoint_lookback_frames(cell, phase, first_step, first_travel):
    # A same-node, same-phase history avoids mixing successive junctions.
    # Bound the lookback in encoder space as well as time.
    return tuple(frame for node, label, step, travel, frame in checkpoint_rgb_history
                 if node == cell and label == phase and step < first_step
                 and 0 <= first_travel - travel <= DEFAULT_STRAIGHT_ENCODER / 2.0)


def write_checkpoint_debug_png(filename, frame):
    """Save an actual camera frame using the standard library, no supervisor."""
    image, width, height = frame
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            rows.extend((camera.imageGetRed(image,width,x,y),
                         camera.imageGetGreen(image,width,x,y),
                         camera.imageGetBlue(image,width,x,y)))
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))
    with open(filename, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB",width,height,8,2,0,0,0))
                + chunk(b"IDAT",zlib.compress(rows)) + chunk(b"IEND",b""))


def save_pending_checkpoint_frames(position, frames, source):
    key = (position, source)
    if not DEBUG_MAPPING or not CHECKPOINT_RGB_DEBUG_IMAGES or key in checkpoint_rgb_debug_saved or not frames:
        return
    try:
        os.makedirs(CHECKPOINT_RGB_DEBUG_DIR, exist_ok=True)
        indices = sorted({0, len(frames)//3, 2*len(frames)//3, len(frames)-1})
        for i in indices:
            filename = os.path.join(CHECKPOINT_RGB_DEBUG_DIR,
                                    f"node_{position[0]}_{position[1]}_{source}_{i}.png")
            write_checkpoint_debug_png(filename, frames[i])
        checkpoint_rgb_debug_saved.add(key)
        mapping_debug_print(f"[CHECKPOINT RGB DEBUG] node={position} | source={source} | saved {len(indices)} frames in {CHECKPOINT_RGB_DEBUG_DIR}")
    except (OSError, ValueError, TypeError, IndexError) as exc:
        mapping_debug_print(f"[CHECKPOINT RGB DEBUG] Could not save frames: {exc}")


def record_checkpoint_rgb(position, frames, source, roi=None):
    """Classify only AFTER ground confirmation, with repeated compatible RGB votes."""
    if (not record_checkpoints or not CHECKPOINT_RGB_ENABLED
            or position not in checkpoint_candidates):
        return
    allowed = checkpoint_candidates[position]
    frames = [frame for frame in frames if frame is not None]
    raw_votes = [checkpoint_rgb_frame(*frame, roi=roi, allowed=allowed) for frame in frames]
    votes = {d for d in raw_votes if d in allowed and raw_votes.count(d) >= CHECKPOINT_RGB_MIN_FRAMES}
    mapping_debug_print(f"[CHECKPOINT RGB] node={position} | source={source} | votes={raw_votes} | compatible={sorted(votes)}")
    if not votes and frames:
        # The patch may be at the edge/top of the image during a turn.
        # Relax HSV only for the blue/green family, not the presence detector.
        stats = []
        fallback = []
        relaxed = allowed.issubset({"1", "4"})
        for frame in frames:
            detail = {}
            fallback.append(checkpoint_rgb_frame(*frame, roi=CHECKPOINT_RGB_FALLBACK_ROI,
                            allowed=allowed, relaxed=relaxed, diagnostics=detail))
            stats.append(detail)
        votes = {d for d in fallback if d in allowed and fallback.count(d) >= CHECKPOINT_RGB_MIN_FRAMES}
        peaks = {d:max((detail.get(d,0) for detail in stats),default=0) for d in sorted(allowed)}
        # The same sequence must not contain both compatible hues, even if
        # one of them appears just once; leave conflicting observations pending.
        seen = {d for d in raw_votes + fallback if d in allowed}
        if len(seen) > 1:
            votes.clear()
        mapping_debug_print(f"[CHECKPOINT RGB FALLBACK] node={position} | source={source} | votes={fallback} | peak_component_pixels={peaks} | compatible={sorted(votes)}")
    if len(votes) != 1 or len({d for d in raw_votes if d in allowed}) > 1:
        if position not in checkpoint_cells:
            save_pending_checkpoint_frames(position, frames, source)
        return
    checkpoint_rgb_evidence.setdefault(position, set()).update(votes)
    resolve_checkpoint_ids()


# Second way to find targets: the colour of the floor around the node ahead,
# seen by the camera from the middle of the corridor (node 75 mm in front).
TARGET_COLORS = {"0": (1.0, 0.0, 0.0), "1": (0.25, 1.0, 0.0), "2": (1.0, 1.0, 0.0),
                 "3": (1.0, 0.0, 1.0), "4": (0.25, 1.0, 1.0), "5": (1.0, 0.45, 0.0)}
TARGET_FLOOR_POINTS = [(x, side * y) for x, y in
                       ((0.060, 0.025), (0.090, 0.030), (0.105, 0.020), (0.115, 0.035))
                       for side in (1, -1)]  # forward, left (m); clear of the lines
CAMERA_X, CAMERA_Z, CAMERA_TILT = 0.03, 0.028, 0.47
target_camera_votes = {}  # node -> {id: number of frames}


def floor_pixel(forward, left, width, height):
    """Image pixel of a floor point given in the robot frame, or None."""
    focal = (width / 2.0) / math.tan(camera.getFov() / 2.0)
    s, k = math.sin(CAMERA_TILT), math.cos(CAMERA_TILT)
    ax, az = forward - CAMERA_X, -CAMERA_Z
    depth = k * ax - s * az
    if depth <= 0.01:
        return None
    u = int(width / 2.0 - focal * left / depth)
    v = int(height / 2.0 - focal * (s * ax + k * az) / depth)
    return (u, v) if 0 <= u < width and 0 <= v < height else None


def vote_target_colour(node, frames):
    """Count the frames in which most floor points around node have one target colour."""
    for image, width, height in frames:
        seen = {}
        for point in TARGET_FLOOR_POINTS:
            pixel = floor_pixel(*point, width, height)
            if pixel is None:
                continue
            i = 4 * (pixel[1] * width + pixel[0])
            b, g, r = image[i], image[i + 1], image[i + 2]
            high = max(r, g, b)
            if high - min(r, g, b) < 70:
                continue  # grey floor or black line
            rgb = (r / high, g / high, b / high)
            digit, distance = min(((d, sum((p - q) ** 2 for p, q in zip(rgb, colour)))
                                   for d, colour in TARGET_COLORS.items()), key=lambda t: t[1])
            if distance < 0.25:
                seen[digit] = seen.get(digit, 0) + 1
        if seen:
            digit = max(seen, key=seen.get)
            if seen[digit] >= 4:
                votes = target_camera_votes.setdefault(node, {})
                votes[digit] = votes.get(digit, 0) + 1


def add_camera_targets(resolved):
    """Fill in the ids that the ground sensors did not find."""
    n_targets = int(custom_value("NTargets", 7))
    best = {}
    for node, votes in target_camera_votes.items():
        digit = max(votes, key=votes.get)
        if (node in resolved or digit in resolved.values() or int(digit) >= n_targets
                or votes[digit] < 2 or not is_checkpoint_node(node)):
            continue
        if digit not in best or votes[digit] > best[digit][0]:
            best[digit] = (votes[digit], node)
    for digit, (_, node) in best.items():
        resolved[node] = digit


def resolve_checkpoint_ids():
    """Use repeated camera evidence, checked against ground reflectance.

    No ID is guessed by discovery order or elimination. Duplicate/conflicting
    RGB IDs remain pending until unambiguous evidence is available.
    The start is the known red checkpoint 0 by the supplied convention.
    """
    global checkpoint_last_identity_status
    if start_junction is None:
        return
    resolved = {start_junction: "0"}
    proposals = {}
    for p, candidates in checkpoint_candidates.items():
        if p == start_junction or p in checkpoint_identity_conflicts:
            continue
        rgb = checkpoint_rgb_evidence.get(p, set()).intersection(candidates)
        if len(rgb) == 1:
            digit = next(iter(rgb))
            if digit != "0":
                proposals.setdefault(digit, []).append(p)
    for digit, positions in proposals.items():
        if len(positions) == 1:
            resolved[positions[0]] = digit
    add_camera_targets(resolved)
    old = dict(checkpoint_cells)
    checkpoint_cells.clear()
    checkpoint_cells.update(resolved)
    names = {d:name for name,d in CHECKPOINT_COLOR_IDS.items()}
    for p,d in resolved.items():
        if old.get(p)!=d:
            mapping_debug_print(f"[CHECKPOINT ID] node={p} | color={names[d]} | id={d}")
    pending = tuple(sorted((p,tuple(sorted(ids)),tuple(sorted(checkpoint_rgb_evidence.get(p,set()))))
                           for p,ids in checkpoint_candidates.items() if p not in resolved))
    status = (tuple(sorted(resolved.items())),pending)
    if status != checkpoint_last_identity_status:
        checkpoint_last_identity_status = status
        if pending:
            mapping_debug_print(f"[CHECKPOINT ID PENDING] node, ground IDs, RGB IDs: {pending}")


def register_checkpoint_identity(position, values):
    ids = checkpoint_reflectance_ids(values)
    if not ids or ids == frozenset(("0",)):
        mapping_debug_print(f"[CHECKPOINT ID REJECTED] node={position} | reflectance={values} | candidates={sorted(ids)}")
        return
    previous = checkpoint_candidates.get(position)
    if previous is not None and not previous.intersection(ids):
        checkpoint_identity_conflicts.add(position)
        mapping_debug_print(f"[CHECKPOINT ID CONFLICT] node={position} | previous={sorted(previous)} | new={sorted(ids)}")
    elif previous is None:
        checkpoint_candidates[position] = ids
        mapping_debug_print(f"[CHECKPOINT GROUND CONFIRMED] node={position} | possible IDs={sorted(ids)}")
    else:
        checkpoint_candidates[position] = previous.intersection(ids)
    resolve_checkpoint_ids()


def reset_motion_checkpoint_samples():
    global dead_end_arrival_state, dead_end_rgb_target
    dead_end_arrival_samples.clear()
    dead_end_arrival_state = None
    dead_end_rgb_history.clear()
    dead_end_rgb_target = None
    checkpoint_rgb_history.clear()
    # Keep the latch across movements, but do not combine short runs from
    # separate motions (their encoder origins differ).
    reject_checkpoint_run()
    motion_checkpoint_samples.clear()


def checkpoint_straight_node(x, y, heading, traveled, target, label):
    """Project side-sensor position onto the nearest node on this corridor.

    Logical pose at action start is a corridor midpoint, not a maze node.
    Adjacent nodes are one logical unit away; successive nodes are two units
    apart. The sensor is forward of the axle, so the change of nearest node
    happens before the end of a full straight movement.
    """
    first_node = step_from_heading(x, y, heading)
    if label == "POST_TURN":
        # No new checkpoint may be created from exit readings alone.
        # The preceding arc already observed the actual junction.
        return None
    # The first short movement keeps the original startup reference.
    if label == "FIRST_STRAIGHT":
        return first_node
    sensor_travel = traveled + CHECKPOINT_SENSOR_FORWARD_ENCODER
    if sensor_travel >= DEFAULT_STRAIGHT_ENCODER:
        corridor = step_from_heading(*first_node, heading)
        return step_from_heading(*corridor, heading)
    return first_node


def is_checkpoint_node(position):
    """A grid node is valid if observed, or at the end of a known open link.

    A forward ground sensor can detect the next node before the camera scan
    registers it as a midpoint. Accept that endpoint without adding fictitious
    junctions or changing the navigation graph.
    """
    if start_junction is None or any((v - origin) % 2 for v, origin in zip(position, start_junction)):
        return False
    if position in midpoint_markers:
        return True
    for heading in range(4):
        corridor = step_from_heading(*position, heading)
        other_node = step_from_heading(*corridor, heading)
        if (other_node, corridor) in export_open_links:
            return True
    return False


def checkpoint_turn_region(phase, traveled, target):
    """Classify the observation location, not the reflectance/color.

    Use normalized mean wheel travel for a symmetric left/right window.
    Exit readings cannot be attributed to the current junction; the next
    movement will observe its own junction independently.
    """
    if phase not in ("goLeft", "goRight") or target <= 0 or not math.isfinite(traveled):
        return "INELIGIBLE"
    fraction = traveled / target
    if fraction < CHECKPOINT_TURN_MIN_PROGRESS:
        return "ENTRY"
    if fraction > CHECKPOINT_TURN_MAX_PROGRESS:
        return "EXIT"
    return "JUNCTION"


def checkpoint_limits(phase):
    if phase in ("goLeft", "goRight"):
        return CHECKPOINT_TURN_MIN_DETECTIONS, CHECKPOINT_TURN_MIN_TRAVEL_ENCODER
    return CHECKPOINT_MIN_DETECTIONS, CHECKPOINT_MIN_TRAVEL_ENCODER


def reject_checkpoint_run():
    """Discard an incomplete candidate without allocating a checkpoint ID."""
    if len(checkpoint_run) >= 3:
        first, last = checkpoint_run[0], checkpoint_run[-1]
        distance = last[2] - first[2]
        position = last[0]
        if position not in checkpoint_cells:
            min_samples, min_span = checkpoint_limits(last[1])
            checkpoint_debug(f"REJECTED | transient reflectance | cell={position} | "
                             f"phase={last[1]} | steps={first[3]}-{last[3]} | "
                             f"samples={len(checkpoint_run)}/{min_samples} | "
                             f"span={distance:.4f}/{min_span:.4f} rad")
    checkpoint_run.clear()


def note_motion_checkpoint(detected, cell, phase="", traveled=None, target=None, values=()):
    global checkpoint_latched, checkpoint_white_run
    if not CHECKPOINTS_ENABLED or not record_checkpoints:
        return
    remember_checkpoint_frame(cell, phase, traveled, target)
    remember_dead_end_rgb_frame(phase, traveled, target)
    if phase == "POST_TURN":
        # Read for diagnostics/rearming only; never confirm from this phase.
        reject_checkpoint_run()
    if checkpoint_latched:
        checkpoint_white_run = checkpoint_white_run + 1 if checkpoint_on_white else 0
        if checkpoint_white_run >= CHECKPOINT_RELEASE_SAMPLES:
            checkpoint_latched = False
            checkpoint_white_run = 0
        return
    if phase == "POST_TURN" or not detected or cell is None or traveled is None or not math.isfinite(traveled):
        reject_checkpoint_run()
        return
    if phase in ("goLeft", "goRight") and (target is None or
            checkpoint_turn_region(phase, traveled, target) != "JUNCTION"):
        reject_checkpoint_run()
        return
    if checkpoint_run:
        previous = checkpoint_run[-1]
        # A run must be continuous, on the same node and same encoder origin.
        if (previous[0] != cell or previous[1] != phase or
                traveled < previous[2] or step_counter != previous[3] + 1):
            reject_checkpoint_run()
    checkpoint_run.append((cell, phase, traveled, step_counter, tuple(values),
                           checkpoint_camera_snapshot()))
    span = traveled - checkpoint_run[0][2]
    min_samples, min_span = checkpoint_limits(phase)
    if len(checkpoint_run) >= min_samples and span >= min_span:
        # Store only a confirmed event. Keep the existing node projection.
        motion_checkpoint_samples.append((cell, phase, traveled, target, step_counter,
                                          len(checkpoint_run), span,
                                          tuple(v for sample in checkpoint_run for v in sample[4]),
                                          checkpoint_lookback_frames(cell, phase, checkpoint_run[0][3], checkpoint_run[0][2])
                                          + tuple(sample[5] for sample in checkpoint_run[-CHECKPOINT_RGB_MAX_GROUND_FRAMES:])))
        checkpoint_run.clear()
        checkpoint_latched = True
        checkpoint_white_run = 0


def commit_motion_checkpoint(cell):
    reject_checkpoint_run()
    if not CHECKPOINTS_ENABLED or not record_checkpoints or start_junction is None:
        motion_checkpoint_samples.clear()
        return
    for position, phase, traveled, target, detected_step, sample_count, span, values, frames in motion_checkpoint_samples:
        if not is_checkpoint_node(position):
            checkpoint_debug(f"REJECTED | unconfirmed node {position} | phase={phase}")
            continue
        # The same starting patch can be sampled from different approach directions.
        if start_junction is not None and (abs(position[0]-start_junction[0]) +
                abs(position[1]-start_junction[1]) <= CHECKPOINT_START_REVISIT_RADIUS):
            continue
        # Keep the existing spatial deduplication, including unresolved nodes.
        nearby = [p for p in checkpoint_candidates if abs(p[0]-position[0]) + abs(p[1]-position[1]) <= CHECKPOINT_REVISIT_RADIUS]
        if nearby:
            position = min(nearby, key=lambda p: abs(p[0]-position[0])+abs(p[1]-position[1]))
        register_checkpoint_identity(position, values)
        if position in checkpoint_candidates:
            # Always classify the images captured with the ground signal.
            # The forward camera can lose sight of a patch beneath the robot;
            # same-node approach frames provide complementary evidence.
            # Conflicting repeated RGB votes leave the identity unresolved.
            record_checkpoint_rgb(position, frames, phase, CHECKPOINT_RGB_NEAR_ROI)
            if position not in checkpoint_cells and position == checkpoint_approach_node:
                record_checkpoint_rgb(position, checkpoint_approach_frames, "APPROACH")
        number = checkpoint_cells.get(position, "pending")
        progress = (f" | encoder={traveled:.4f}/{target:.4f} rad"
                    if traveled is not None and target is not None else "")
        checkpoint_debug(f"COLOR DETECTED | NEW CHECKPOINT {number} | cell={position} | "
                         f"step={detected_step} | phase={phase}{progress} | "
                         f"samples={sample_count} | span={span:.4f} rad | committed={step_counter}")
    motion_checkpoint_samples.clear()


def note_dead_end_arrival(label, traveled, target, l, c, r, detected):
    """Keep a continuous, strong lateral signal close to a movement end.

    This is evidence only: the next camera scan must confirm a dead end.
    In particular, a normal corner cannot allocate an ID via this buffer.
    """
    if not CHECKPOINTS_ENABLED or not record_checkpoints:
        return
    if label not in ("POST_TURN", "STRAIGHT", "STRAIGHT_AFTER_TURN", "CONSECUTIVE_STRAIGHT"):
        return
    remaining = target - traveled
    strong = (detected and c < GROUND_BLACK_THRESHOLD
              and min(white_reference_left-l, white_reference_right-r)
                  >= CHECKPOINT_DEAD_END_ARRIVAL_MIN_DELTA)
    if not strong or not 0 <= remaining <= CHECKPOINT_DEAD_END_ARRIVAL_WINDOW:
        dead_end_arrival_samples.clear()
        return
    if dead_end_arrival_samples:
        last = dead_end_arrival_samples[-1]
        if label != last[0] or step_counter != last[3]+1 or traveled < last[1]:
            dead_end_arrival_samples.clear()
    dead_end_arrival_samples.append((label, traveled, target, step_counter, l, r,
                                     checkpoint_camera_snapshot()))
    values = [v for sample in dead_end_arrival_samples for v in sample[4:6]]
    if (max(values)-min(values) > CHECKPOINT_DEAD_END_MAX_VARIATION
            or not any(lo <= min(values) and max(values) <= hi
                       for lo, hi in CHECKPOINT_REFLECTANCE_BANDS)):
        dead_end_arrival_samples[:] = [dead_end_arrival_samples[-1]]


def dead_end_arrival_evidence(state):
    if dead_end_arrival_state != state or len(dead_end_arrival_samples) < CHECKPOINT_DEAD_END_SAMPLES:
        return None
    first, last = dead_end_arrival_samples[0], dead_end_arrival_samples[-1]
    span = last[1] - first[1]
    if (span < CHECKPOINT_DEAD_END_ARRIVAL_MIN_SPAN
            or last[2]-last[1] > CHECKPOINT_DEAD_END_ARRIVAL_MAX_REMAINING):
        return None
    return last[3], len(dead_end_arrival_samples), span


def confirm_dead_end_checkpoint(available_moves):
    """Observe the terminal node before reversing, without moving the robot.

    Only an empty camera scan at the end of a confirmed incoming corridor
    qualifies. A known open branch contradicting that scan disqualifies it.
    Require stable, simultaneous lateral readings on fresh stationary frames.
    The usual moving/turn filters and deduplication are left unchanged.
    """
    if (not CHECKPOINTS_ENABLED or not record_checkpoints or available_moves
            or start_junction is None):
        return False
    current = (grid_x, grid_y)
    position = step_from_heading(*current, grid_heading)
    previous = step_from_heading(*current, (grid_heading + 2) % 4)
    state = (*current, grid_heading)
    reasons = []
    if state in scan_conflicts or junction_links.get(position, set()) - {current}:
        reasons.append("known branch conflicts with empty scan")
    if current not in traversed_junction_links.get(previous, set()):
        reasons.append("incoming corridor not physically confirmed")
    if not is_checkpoint_node(position):
        reasons.append("invalid checkpoint node")
    if reasons:
        mapping_debug_print(f"[CHECKPOINT] DEAD END SKIPPED | node={position} | reasons={'; '.join(reasons)}")
        return False
    if any(abs(x-position[0]) + abs(y-position[1]) <= CHECKPOINT_REVISIT_RADIUS
           for x, y in checkpoint_cells):
        checkpoint_debug(f"DEAD END SKIPPED | node={position} | already mapped")
        return False
    arrival = dead_end_arrival_evidence(state)
    mapping_debug_print(f"[CHECKPOINT] DEAD END CHECK | node={position} | arrival_samples={len(dead_end_arrival_samples)} | arrival_valid={arrival is not None}")
    set_wheel_speeds(0.0, 0.0)
    origin = read_encoders()
    run = []
    for i in range(CHECKPOINT_DEAD_END_MAX_FRAMES):
        if i and not motion_step():
            return False
        dl, dr, _ = encoder_delta(origin, read_encoders())
        if not all(math.isfinite(v) for v in (dl, dr)) or max(abs(dl), abs(dr)) > CHECKPOINT_DEAD_END_MAX_DRIFT:
            mapping_debug_print(f"[CHECKPOINT] DEAD END REJECTED | node={position} | robot not stationary")
            return False
        l, c, r = gs_left.getValue(), gs_center.getValue(), gs_right.getValue()
        detected = detect_checkpoint_label(l, c, r, l < GROUND_BLACK_THRESHOLD,
                    c < GROUND_BLACK_THRESHOLD, r < GROUND_BLACK_THRESHOLD,
                    phase="DEAD_END_SCAN")
        if not detected:
            run.clear()
        else:
            run.append((l, r, checkpoint_camera_snapshot(), step_counter))
            values = [v for pair in run for v in pair[:2]]
            # Keep one coherent reflectance band throughout the observation.
            if (max(values)-min(values) > CHECKPOINT_DEAD_END_MAX_VARIATION
                    or not any(lo <= min(values) and max(values) <= hi
                               for lo, hi in CHECKPOINT_REFLECTANCE_BANDS)):
                run = [run[-1]]
        checkpoint_debug(f"DEAD END SAMPLE | step={step_counter} | node={position} | "
                         f"L={l:.1f} C={c:.1f} R={r:.1f} | candidate={detected} | "
                         f"stable={len(run)}/{CHECKPOINT_DEAD_END_SAMPLES}")
        if len(run) >= CHECKPOINT_DEAD_END_SAMPLES:
            ground_frames = [(pair[3], pair[2]) for pair in run]
            # Include arrival evidence only when independently validated and
            # compatible with the stationary ground family.
            values = tuple(v for pair in run for v in pair[:2])
            if arrival is not None:
                arrival_values = tuple(v for sample in dead_end_arrival_samples for v in sample[4:6])
                if checkpoint_reflectance_ids(values) == checkpoint_reflectance_ids(arrival_values):
                    ground_frames.extend((sample[3], sample[6]) for sample in dead_end_arrival_samples)
            mapping_debug_print(f"[CHECKPOINT] DEAD END GROUND CONFIRMED | node={position} | source=SCAN | samples={len(run)}")
            motion_checkpoint_samples.append((position, "DEAD_END_SCAN", None, None,
                                              step_counter, len(run), 0.0, values,
                                              terminal_checkpoint_frames(position, ground_frames)))
            commit_motion_checkpoint(current)
            return position in checkpoint_candidates
    if arrival is not None:
        detected_step, count, span = arrival
        mapping_debug_print(f"[CHECKPOINT] DEAD END ARRIVAL CONFIRMED | node={position} | samples={count} | span={span:.4f} rad")
        motion_checkpoint_samples.append((position, "DEAD_END_ARRIVAL", None, None,
                                          detected_step, count, span,
                                          tuple(v for sample in dead_end_arrival_samples for v in sample[4:6]),
                                          terminal_checkpoint_frames(position, [(sample[3], sample[6]) for sample in dead_end_arrival_samples])))
        commit_motion_checkpoint(current)
        return position in checkpoint_candidates
    mapping_debug_print(f"[CHECKPOINT] DEAD END REJECTED | node={position} | insufficient stable readings and arrival evidence")
    return False


# =============================================================
# PATH EXPORT (only '-' and '|')
# =============================================================

def is_floor_cell(x, y):
    """True if cell (x, y) is a corridor: visited, midpoint, frontier, or robot position."""
    return ((x, y) in grid_map
            or (x, y) in midpoint_markers
            or (x, y) in frontier_cells
            or (x, y) in mapped_only_cells
            or (x, y) == (grid_x, grid_y))

def render_export_map():
    """Display exactly the same map layout as planning.out."""
    lines, _, _ = render_mapping_grid()
    return "\n".join(lines)

# -------------------------------------------------------------
# MAP FILE (fixed grid, same layout as the reference MazeMap.write)
# -------------------------------------------------------------
MAPPING_FILENAME = "mapping.map"  # The assignment asks for a .map file
MAPPING_ROWS = 21
MAPPING_COLS = 49


def mapping_symbols():
    """Export each positively observed or traversed exit as a segment.

    Junctions are two logical units apart; a corridor is the segment midpoint.
    Like MazeMap.write(), an open segment need not wait for a scan from its
    opposite end. Keep two-sided evidence as well, and do not invent a segment
    behind the initial pose solely from its incoming half-cell.
    """
    symbols = {}
    if start_junction is None:
        return symbols
    sx, sy = start_junction
    for (x, y), links in junction_links.items():
        if (x-sx) % 2 or (y-sy) % 2:
            continue
        for dx, dy, symbol in ((1, 0, "-"), (-1, 0, "-"),
                               (0, 1, "|"), (0, -1, "|")):
            corridor = (x+dx, y+dy)
            if corridor not in links:
                continue
            other = (x+2*dx, y+2*dy)
            if (((x, y), corridor) in export_open_links
                    or corridor in junction_links.get(other, set())):
                symbols[corridor] = symbol  # Same midpoint from either end.
    return symbols


def mapping_bounds():
    """Fixed 49 x 21 grid with checkpoint 0 at the centre."""
    sx, sy = start_junction if start_junction is not None else (0, 0)
    return (sx - MAPPING_COLS // 2, sx + MAPPING_COLS // 2,
            sy - MAPPING_ROWS // 2, sy + MAPPING_ROWS // 2)


def render_mapping_grid():
    """North at top, node digits on even/even positions, links between nodes."""
    min_x, max_x, min_y, max_y = mapping_bounds()
    grid = [[" "] * MAPPING_COLS for _ in range(MAPPING_ROWS)]
    out_of_grid = inconsistent = 0
    if start_junction is None:
        return ["".join(row) for row in grid], 0, 0
    sx, sy = start_junction
    for (x, y), symbol in mapping_symbols().items():
        if not (min_x <= x <= max_x and min_y <= y <= max_y):
            out_of_grid += 1
            continue
        grid[max_y-y][x-min_x] = symbol
    # Never overwrite a path segment with a checkpoint, or duplicate the start.
    grid[MAPPING_ROWS // 2][MAPPING_COLS // 2] = "0"
    for (x, y), digit in checkpoint_cells.items():
        if (x, y) == start_junction or digit == "0":
            continue
        if not is_checkpoint_node((x, y)):
            inconsistent += 1
            continue
        if not (min_x <= x <= max_x and min_y <= y <= max_y):
            out_of_grid += 1
            continue
        grid[max_y-y][x-min_x] = digit
    return ["".join(row) for row in grid], out_of_grid, inconsistent


def export_map_to_txt(filename=MAPPING_FILENAME, allow_partial=False):
    """Export only planning.out, with checkpoints and no row numbers."""
    lines, out_of_grid, inconsistent = render_mapping_grid()
    try:
        with open(filename, "w", encoding="utf-8", newline="\n") as file:
            file.write("\n".join(lines) + "\n")
        debug_print(f"[EXPORT] Map with checkpoints written to '{os.path.abspath(filename)}' ({len(lines)} rows x {len(lines[0])} columns)")
    except OSError as error:
        mapping_debug_print(f"[EXPORT] Unable to write '{filename}': {error}")
        return False
    if out_of_grid or inconsistent:
        mapping_debug_print(f"[EXPORT] WARNING: {out_of_grid} outside grid, {inconsistent} inconsistent checkpoints")
    return allow_partial or (not out_of_grid and not inconsistent)


traversed_junction_links = {}

def move_on_grid(action):
    """Commit the logical pose only after a successful physical movement."""
    global grid_x, grid_y, grid_heading
    if action == "TURN180":
        grid_heading = (grid_heading + 2) % 4
        return  # A U-turn neither visits a new cell nor discovers a junction.
    old_heading = grid_heading
    mid = step_from_heading(grid_x, grid_y, grid_heading)
    midpoint_markers.add(mid)
    crossed_junctions.add(mid)
    register_link(mid, (grid_x, grid_y))
    grid_heading = (grid_heading + {"STRAIGHT": 0, "LEFT": -1, "RIGHT": 1}[action]) % 4
    grid_x, grid_y = step_from_heading(*mid, grid_heading)
    cell = (grid_x, grid_y)
    register_link(mid, cell)
    export_open_links.add((mid, cell))
    traversed_junction_links.setdefault(mid, set()).update((step_from_heading(*mid, (old_heading + 2) % 4), cell))
    if cell in frontier_cells or (cell not in grid_map and cell != start_cell):
        state_action_attempts.clear()
    frontier_cells.discard(cell)
    mapped_only_cells.discard(cell)
    if cell != start_cell:
        grid_map[cell] = min(grid_map.get(cell, 0), 998) + 1
        if grid_map[cell] >= 999:
            grid_map[cell] = 998
    mark_lateral_corridor_walls(grid_x, grid_y, grid_heading)
    skip_redundant_connections()
    blocked_cells.difference_update(midpoint_markers | frontier_cells | mapped_only_cells | set(grid_map) | {start_cell})

def log_step_status(action_name="", details=""):
    if not debug_enabled():
        return
    display_heading = grid_heading
    orientations = {0: "North", 1: "East", 2: "South", 3: "West"}
    debug_print(f"\n" + "-" * 70)
    debug_print(f"[STEP #{step_counter:04d}] Action: {action_name}")
    debug_print(f"  Logical Position  : Cell ({grid_x}, {grid_y}) | Facing: {orientations[display_heading]}")

    map_boundary = action_name in ("Decision making", "Scan complete", "Movement complete", "Mapping complete", "Movement failed", "Return step", "Return complete", "Return failed")
    if DEBUG_MAP_EVERY_STEP or map_boundary:
        debug_print("  Virtual map:")
        debug_print(render_map())
        if DEBUG_EXPORT_MAP and map_boundary:
            debug_print("  planning.out (paths and checkpoints):")
            debug_print("\n".join(render_mapping_grid()[0]))
        debug_print(f"  Legend            : ^ > v <=robot heading, o=junction, .=already seen, m=mapped not driven, #=dead end, {FRONTIER_SYMBOL}=unexplored(frontier), {UNEXPLORED_SYMBOL}=unknown, 1..9=visits")
        debug_print(f"  Scan conflicts    : {sorted(scan_conflicts)}")
    debug_print(f"  Orientation       : logical heading={grid_heading} (no physical heading sensor)")
    if action_name in ("goStraight", "goLeft", "goRight", "turn180", "POST_TURN", "Movement failed"):
        debug_print("  Position note     : map shows last confirmed logical pose, not a measured physical position")
    if details: debug_print(f"  Details           : {details}")
    debug_print("-" * 70)


# -------------------------------------------------------------
# CAMERA IMAGE ANALYSIS
# -------------------------------------------------------------
def analyze_borders(image, width, height, side_scan_rows=None):
    """Returns open directions; mapping lateral rows by default, tour rows when supplied."""
    center_x = int(width / 2)
    scan_rows = MAPPING_TURN_SCAN_ROWS if side_scan_rows is None else side_scan_rows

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
    if debug_enabled() and DEBUG_ENCODERS:
        debug_print(message)


def set_wheel_speeds(left, right):
    left_motor.setVelocity(left)
    right_motor.setVelocity(right)


TIME_MARGIN = 3.0  # Stop this long before FinalTime, so the files are always saved


def custom_value(name, default):
    """Value from customData, e.g. "FinalTime 450.0 NTargets 5"."""
    words = robot.getCustomData().split()
    try:
        return float(words[words.index(name) + 1])
    except (ValueError, IndexError):
        return default


def motion_step():
    global step_counter
    if robot.step(timestep) == -1:
        return False
    if robot.getTime() > custom_value("FinalTime", 300.0) - TIME_MARGIN:
        set_wheel_speeds(0.0, 0.0)
        return False
    step_counter += 1
    return True


# The most recent camera frames from the end of a straight/turn exit.
# No simulator step is performed between a rolling scan and the next action.
rolling_junction_frames = deque(maxlen=CAMERA_SCAN_FRAMES)


def junction_frame():
    image = camera.getImage()
    return (bytes(image), camera.getWidth(), camera.getHeight()) if image else None


def stop_and_settle():
    rolling_junction_frames.clear()
    set_wheel_speeds(0.0, 0.0)
    for _ in range(SETTLE_STEPS):
        if not motion_step():
            return False
    return True


def junction_scan_frames(use_rolling=True):
    """Consume the last CAMERA_SCAN_FRAMES images, or scan safely at rest.

    Return (frames, rolling). None means the simulator stopped. A rolling
    scan never advances the simulator: distances remain owned by the motors.
    """
    if (use_rolling and len(rolling_junction_frames) == CAMERA_SCAN_FRAMES
            and all(frame is not None for frame in rolling_junction_frames)):
        frames = list(rolling_junction_frames)
        rolling_junction_frames.clear()
        return frames, True
    if not stop_and_settle():
        return None, False
    frames = []
    for i in range(CAMERA_SCAN_FRAMES):
        if i and not motion_step():
            return None, False
        frame = junction_frame()
        if frame is not None:
            frames.append(frame)
    return frames, False


def junction_observations(frames, side_scan_rows=None):
    observed = set()
    for image, width, height in frames:
        if width >= 31 and height >= 26:
            observed.update(analyze_borders(image, width, height, side_scan_rows=side_scan_rows))
    return observed


class TourTurnTrigger:
    """One planned corner, armed only on the approach to its own node.

    Use the mapping's analyze_borders and three-frame union, but scan
    lower lateral rows for the turn trigger. No additional simulator
    steps, image thresholds, or rotation calibration.
    The encoder window separates the preceding junction from this one;
    nominal distance is not a successful completion condition.
    """
    def __init__(self, node, action, earliest, nominal):
        if action not in ("LEFT", "RIGHT") or not 0 <= earliest < nominal:
            raise ValueError("Invalid camera turn approach")
        self.node = node
        self.action = action
        self.earliest = earliest
        self.nominal = nominal
        # Reuse the existing bounded scan-search distance as a safety limit.
        self.limit = nominal + TOUR_SCAN_PROBE_ENCODER
        self.frames = deque(maxlen=CAMERA_SCAN_FRAMES)
        self.observed = set()
        self.confirmed = False
        self.distance = None

    def observe(self, traveled):
        if self.confirmed:
            return True
        if traveled < self.earliest:
            return False
        frame = junction_frame()
        if frame is None or frame[1] < 31 or frame[2] < 26:
            self.frames.clear()
            self.observed = set()
            return False
        # Same mapping routine, with the closer lateral scan zone.
        self.frames.append(junction_observations([frame], side_scan_rows=TOUR_TURN_SCAN_ROWS))
        self.observed = set().union(*self.frames)
        if len(self.frames) == CAMERA_SCAN_FRAMES and self.action in self.observed:
            self.confirmed = True
            self.distance = traveled
            debug_print(f"[TOUR TURN TRIGGER] node={self.node} | planned={self.action} | "
                        f"observed={sorted(self.observed)} | travel={traveled:.4f} rad | "
                        f"nominal={self.nominal:.4f} | offset={traveled-self.nominal:+.4f} rad")
        return self.confirmed

    def fail(self, traveled):
        set_wheel_speeds(0.0, 0.0)
        debug_print(f"[TOUR STOP] Camera did not trigger {self.action} at {self.node} | "
              f"travel={traveled:.4f} | limit={self.limit:.4f} | "
              f"observed={sorted(self.observed)}")
        return False


def read_encoders():
    return left_encoder.getValue(), right_encoder.getValue()


def encoder_delta(start, current):
    dl = current[0] - start[0]
    dr = current[1] - start[1]
    return dl, dr, (dl + dr) / 2.0


def intersection_log(phase, event, node, action, observed=None, expected=None,
                     destination=None, origin=None, detail=None):
    """Optional intersection trace; logical pose only, no extra robot.step()."""
    if not (DEBUG_PLANNING if phase == "PLANNING" else DEBUG_MAPPING):
        return None
    enc = read_encoders()
    gs = (gs_left.getValue(), gs_center.getValue(), gs_right.getValue())
    gs_text = ",".join(f"{name}={v:.1f}({'N' if v < GROUND_BLACK_THRESHOLD else 'B'})"
                       for name, v in zip(("L", "C", "R"), gs))
    camera_text = "NOT_CHECKED" if observed is None else str(sorted(observed))
    expected_text = "N/A" if expected is None else str(sorted(expected))
    parts = [f"[INTERSECTION {phase} {event}] step={step_counter}",
             f"time={robot.getTime():.3f}s", f"cell=({grid_x},{grid_y})",
             f"node={node}", f"heading={HEADING_NAMES[grid_heading]}",
             f"action={action}", f"camera={camera_text}", f"map_branches={expected_text}",
             f"checkpoint={checkpoint_cells.get(node, '-')}",
             f"GS[{gs_text}]", f"enc_abs L={enc[0]:.4f} R={enc[1]:.4f} rad"]
    if destination is not None:
        parts.append(f"destination={destination}")
    if origin is not None:
        dl, dr, mean = encoder_delta(origin, enc)
        parts.append(f"enc_delta L={dl:.4f} R={dr:.4f} mean={mean:.4f} L-R={dl-dr:+.4f} rad")
    if detail is not None:
        parts.append(detail)
    # Follow the corresponding phase debug switch; RETURN belongs to mapping.
    print(" | ".join(parts), flush=True)
    return enc


def should_disable_ground_correction(chosen_move, available_moves, traveled, target):
    """True only inside the tunable encoder window of a lateral junction."""
    return (chosen_move == "STRAIGHT"
            and any(move in available_moves for move in ("LEFT", "RIGHT"))
            and JUNCTION_GROUND_OFF_START <= traveled / target < JUNCTION_GROUND_OFF_END)


MAX_ALIGNMENT_CHANGE = 0.25  # rad of wheel difference, about 5 degrees


def goStraight(target=DEFAULT_STRAIGHT_ENCODER, speed=MAX_SPEED, label="STRAIGHT",
               use_ground_correction=True, lateral_branches=(),
               progress_offset=0.0, ground_correction_start=0.0,
               junction_reference_target=None, stop_at_end=False, turn_trigger=None):
    """One straight action; normal intersections have no braking ramp or stop."""
    if target <= 0 or speed <= 0:
        raise ValueError("Straight target and speed must be positive")
    if not 0 <= JUNCTION_GROUND_OFF_START < JUNCTION_GROUND_OFF_END <= 1:
        raise ValueError("Invalid junction ground correction window")
    junction_target = target + progress_offset if junction_reference_target is None else junction_reference_target
    if junction_target <= 0:
        raise ValueError("Invalid junction reference distance")
    if turn_trigger is not None:
        if stop_at_end or not math.isclose(target, turn_trigger.nominal):
            raise ValueError("Camera turn trigger requires a rolling approach")
        if not math.isfinite(turn_trigger.limit) or turn_trigger.limit < target:
            raise ValueError("Invalid camera approach limit")
        debug_print(f"[TOUR TURN ARMED] node={turn_trigger.node} | planned={turn_trigger.action} | "
                    f"window={turn_trigger.earliest:.4f}..{turn_trigger.limit:.4f} rad | "
                    f"nominal={target:.4f}")
    motion_limit = target if turn_trigger is None else turn_trigger.limit
    rolling_junction_frames.clear()
    start = read_encoders()
    alignment_reference = 0.0
    previous_junction_window = None
    max_steps = max(1, int(STRAIGHT_TIMEOUT_SECONDS * 1000 / timestep))
    encoder_log(f"[ENC START] {label} | cell=({grid_x},{grid_y}) | "
                f"target={target:.4f} rad | L0={start[0]:.4f} R0={start[1]:.4f} | "
                f"Ground correction={'ON (junction window applies)' if use_ground_correction and lateral_branches else 'ON' if use_ground_correction else 'OFF'}")

    for n in range(1, max_steps + 1):
        dl, dr, traveled = encoder_delta(start, read_encoders())
        if turn_trigger is not None:
            # The camera, not the nominal encoder target, completes the approach.
            # Check before commanding or stepping the motors: the next action
            # can immediately issue the calibrated turn command.
            if traveled <= motion_limit + 1e-9 and turn_trigger.observe(traveled):
                return True
            if traveled >= motion_limit:
                return turn_trigger.fail(traveled)
        remaining = motion_limit - traveled
        if remaining <= 0:
            if stop_at_end and not stop_and_settle():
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
        # Use the encoder distance at the moment of sensing, including the
        # forward mounting offset of the ground sensors.
        cp_position = checkpoint_straight_node(grid_x, grid_y, grid_heading, traveled, target, label)
        cp_detected = detect_checkpoint_label(v_left, v_center, v_right,
                            is_left_black, is_center_black, is_right_black, phase=label)
        if debug_enabled() and record_checkpoints and CHECKPOINTS_ENABLED and label == "POST_TURN" and cp_detected:
            checkpoint_debug(f"IGNORED | POST_TURN only | step={step_counter} | "
                             f"encoder={traveled:.4f}/{target:.4f} | "
                             f"L={v_left:.1f} C={v_center:.1f} R={v_right:.1f}")
        note_dead_end_arrival(label, traveled, target, v_left, v_center, v_right, cp_detected)
        note_motion_checkpoint(cp_detected, cp_position, label, traveled, target,
                               checkpoint_sample_values(v_left, v_center, v_right))
        # Full requested speed through ordinary intersections. Retain the
        # old braking ramp only when we actually need to stop at a node.
        base = (min(speed, max(MIN_STRAIGHT_SPEED, speed * remaining / SLOWDOWN_ENCODER_RAD))
                if stop_at_end else speed)

        # Outside the junction window, both ground corrections are available.
        # Inside it, ignore only the side(s) with a known lateral branch.
        if label == "TURN_CENTER_APPROACH":
            # Keep line correction until the final short approach to the spin.
            junction_window = remaining <= TURN_APPROACH_GROUND_OFF_LAST
        else:
            junction_window = should_disable_ground_correction(
                "STRAIGHT", lateral_branches, traveled + progress_offset, junction_target)
        if lateral_branches and junction_window != previous_junction_window:
            debug_print(f"[JUNCTION] progress={traveled:.4f}/{target:.4f} rad "
                        f"({100*traveled/target:.1f}%) | "
                        f"{'Ground correction MASKED for ' + str(list(lateral_branches)) if junction_window else 'Ground correction ON (both sides)'}")
        previous_junction_window = junction_window
        allow_ground = use_ground_correction and traveled >= ground_correction_start
        allow_left = allow_ground and not (junction_window and "LEFT" in lateral_branches)
        allow_right = allow_ground and not (junction_window and "RIGHT" in lateral_branches)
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
            if not allow_ground:
                correction_state = "GROUND CORRECTION OFF / ENCODER ALIGNMENT"
            elif junction_window:
                correction_state = f"JUNCTION: GROUND CORRECTION MASKED {list(lateral_branches)} / ENCODER ALIGNMENT"
            else:
                correction_state = "PERFECTLY CENTERED" if is_center_black and not (is_left_black or is_right_black) else "ENCODER ALIGNMENT"

        # Limit only the last simulation tick if it would pass the encoder
        # target. Preserve the steering ratio, and avoid a sub-resolution crawl.
        # There is no 0.8-rad deceleration zone for a rolling intersection.
        if not stop_at_end:
            dt = timestep / 1000.0
            predicted = (left_speed + right_speed) * 0.5 * dt
            if predicted > remaining:
                scale = min(1.0, max(remaining, min(speed, MIN_STRAIGHT_SPEED) * dt) / predicted)
                left_speed *= scale
                right_speed *= scale
        set_wheel_speeds(left_speed, right_speed)
        debug_print(f"  [GROUND SENSORS DEBUG] GS [L:{v_left:.0f} {'[BLACK]' if is_left_black else '[WHITE]'} | "
                    f"C:{v_center:.0f} {'[BLACK]' if is_center_black else '[WHITE]'} | "
                    f"R:{v_right:.0f} {'[BLACK]' if is_right_black else '[WHITE]'}] -> Status: {correction_state}")
        distance_status = (f"Traveled: {traveled:.4f} / {target:.4f} rad | Remaining: {remaining:.4f} rad"
                           if turn_trigger is None else
                           f"Traveled: {traveled:.4f} rad | Nominal: {target:.4f} | Camera search remaining: {remaining:.4f} rad")
        log_step_status("POST_TURN" if label == "POST_TURN" else "goStraight", f"{label} | {distance_status} | "
                        f"L={dl:.4f} R={dr:.4f} | "
                        f"L-R={dl-dr:+.4f} rad | {correction_state} | "
                        f"Motor speeds L={left_speed:.3f} R={right_speed:.3f} rad/s")
        if debug_enabled() and DEBUG_ENCODERS and DEBUG_ENCODER_EVERY_N_STEPS > 0 and n % DEBUG_ENCODER_EVERY_N_STEPS == 0:
            encoder_log(f"[ENC RUN] {label} | L={dl:.4f} R={dr:.4f} mean={traveled:.4f} "
                        f"remaining={remaining:.4f} | {correction_state}")
        if not motion_step():
            return False
        if not stop_at_end:
            rolling_junction_frames.append(junction_frame())
        if ground_corrected:
            # Only update the reference after an actual ground correction.
            # A lateral branch must not reset encoder alignment.
            dl, dr, _ = encoder_delta(start, read_encoders())
            # Keep only a small part of the correction angle: the robot used to
            # drive on up to 25 degrees off the line and left it at the next turn.
            alignment_reference = max(-MAX_ALIGNMENT_CHANGE, min(MAX_ALIGNMENT_CHANGE, dl - dr))

    # Include the last simulation step before declaring a timeout.
    dl, dr, traveled = encoder_delta(start, read_encoders())
    if turn_trigger is not None:
        if traveled <= motion_limit + 1e-9 and turn_trigger.observe(traveled):
            return True
        return turn_trigger.fail(traveled)
    if traveled >= target:
        if stop_at_end and not stop_and_settle():
            return False
        dl, dr, actual = encoder_delta(start, read_encoders())
        encoder_log(f"[ENC END] {label} | target={target:.4f} rad | L={dl:.4f} R={dr:.4f} "
                    f"mean={actual:.4f} | overshoot={actual-target:+.4f} rad | L-R={dl-dr:+.4f} rad")
        return True
    stop_and_settle()
    debug_print(f"[ENC ERROR] {label}: timeout, only {traveled:.4f}/{target:.4f} rad. Exploration stopped.")
    return False


def post_turn_straight(speed=MAX_SPEED, turn_trigger=None, post_target=None):
    """Encoder-controlled straight exit, with optional ground correction."""
    target = POST_TURN_ENCODER if post_target is None else post_target
    if not math.isfinite(target) or target < 0:
        raise ValueError("Post-turn encoder target must be finite and nonnegative")
    if target == 0:
        if turn_trigger is not None:
            raise ValueError("Camera turn approach requires positive POST_TURN_ENCODER")
        debug_print("[POST_TURN] Skipped (zero encoder target)")
        return True
    debug_print(f"[POST_TURN] target={target:.5f} rad | "
                f"GROUND CORRECTION {'ON' if POST_TURN_GROUND_CORRECTION else 'OFF'}")
    # Fresh encoder origin, no lateral junction masking or routine stop at exit.
    return goStraight(target=target, speed=speed, label="POST_TURN",
                      use_ground_correction=POST_TURN_GROUND_CORRECTION,
                      lateral_branches=(), turn_trigger=turn_trigger)


def encoder_turn(name, targets, left_speed, right_speed):
    """Control each wheel to its own signed relative encoder target."""
    rolling_junction_frames.clear()
    start = read_encoders()
    max_steps = max(1, int(TURN_TIMEOUT_SECONDS * 1000 / timestep))
    encoder_log(f"[TURN START] {name} | targets L={targets[0]:.5f} R={targets[1]:.5f} rad | Ground correction OFF")
    for n in range(max_steps + 1):
        dl, dr, _ = encoder_delta(start, read_encoders())
        progress = [value / target for value, target in zip((dl, dr), targets)]
        if not all(math.isfinite(v) for v in progress):
            stop_and_settle()
            debug_print(f"[TURN ERROR] {name}: invalid encoder reading")
            return False
        if min(progress) >= 1.0:
            # Hand off directly to the next movement without a settling step.
            # The next motor command is issued before advancing the simulator.
            encoder_log(f"[TURN END] {name} | L={dl:.5f} R={dr:.5f} rad | "
                        f"errors L={dl-targets[0]:+.5f} R={dr-targets[1]:+.5f} rad | difference={dr-dl:.5f}")
            return True
        if n == max_steps:
            break
        if record_checkpoints and name in ("goLeft", "goRight", "turn180"):
            vl, vc, vr = gs_left.getValue(), gs_center.getValue(), gs_right.getValue()
            # Distance along the arc, from actual wheel encoder deltas.
            arc_travel = (abs(dl) + abs(dr)) / 2.0
            arc_target = (abs(targets[0]) + abs(targets[1])) / 2.0
            region = checkpoint_turn_region(name, arc_travel, arc_target)
            eligible = region == "JUNCTION"
            position = step_from_heading(grid_x, grid_y, grid_heading) if eligible else None
            cp_detected = detect_checkpoint_label(vl, vc, vr, vl < GROUND_BLACK_THRESHOLD,
                            vc < GROUND_BLACK_THRESHOLD, vr < GROUND_BLACK_THRESHOLD, phase=name)
            if debug_enabled() and CHECKPOINTS_ENABLED:
                checkpoint_debug(f"TURN SAMPLE | step={step_counter} | phase={name} | "
                                 f"node={position} | arc={arc_travel:.4f}/{arc_target:.4f} | "
                                 f"L={vl:.1f} C={vc:.1f} R={vr:.1f} | "
                                 f"ref L={white_reference_left:.1f} R={white_reference_right:.1f} | "
                                 f"pair={'C+R' if cp_detected and vl < GROUND_BLACK_THRESHOLD else 'L+C' if cp_detected and vr < GROUND_BLACK_THRESHOLD else 'L+R' if cp_detected else 'none'} | "
                                 f"candidate={cp_detected} | region={region} | "
                                 f"progress={100.0 * arc_travel / arc_target:.1f}% | "
                                 f"eligible={eligible} | latched={checkpoint_latched}")
            note_motion_checkpoint(cp_detected, position, name, arc_travel, arc_target,
                                   checkpoint_sample_values(vl, vc, vr))
        # No common braking ramp. Retain the wheel synchronization and
        # stop an individual wheel only when its own target is reached.
        # Limit the last tick if needed, with a small minimum command to
        # avoid stalling below the encoder resolution.
        speeds = []
        dt = timestep / 1000.0
        for i, nominal in enumerate((left_speed, right_speed)):
            ahead = max(0.0, progress[i] - progress[1-i])
            factor = max(0.2, 1.0 - 4.0*ahead)
            remaining = abs(targets[i]) * max(0.0, 1.0 - progress[i])
            if remaining == 0.0:
                speeds.append(0.0)
            else:
                magnitude = min(abs(nominal) * factor,
                                max(remaining / dt, abs(nominal) * 0.2))
                speeds.append(math.copysign(magnitude, nominal))
        set_wheel_speeds(*speeds)
        log_step_status(name, f"Encoder turn | L={dl:.4f}/{targets[0]:.4f} R={dr:.4f}/{targets[1]:.4f} rad | Motor speeds L={speeds[0]:.3f} R={speeds[1]:.3f} | Ground correction OFF")
        if debug_enabled() and DEBUG_ENCODERS and DEBUG_ENCODER_EVERY_N_STEPS > 0 and n % DEBUG_ENCODER_EVERY_N_STEPS == 0:
            encoder_log(f"[TURN RUN] {name} | L={dl:.4f}/{targets[0]:.4f} R={dr:.4f}/{targets[1]:.4f}")
        if not motion_step():
            return False
    stop_and_settle()
    debug_print(f"[TURN ERROR] {name}: timeout L={dl:.4f} R={dr:.4f}; targets={targets}")
    return False


def controlled_turn(name, targets, left_speed, right_speed, speed, turn_trigger=None, post_target=None):
    global checkpoint_latched, checkpoint_white_run
    if record_checkpoints and CHECKPOINTS_ENABLED and name in ("goLeft", "goRight"):
        # The next 90-degree turn is an independent node observation. A
        # lingering latch from the previous patch must not hide this node.
        # Duplicate IDs are still prevented by commit_motion_checkpoint().
        reject_checkpoint_run()
        checkpoint_latched = False
        checkpoint_white_run = 0
    quarter_turn = name in ("goLeft", "goRight")
    if quarter_turn:
        # The old arc translated through the junction. A spin does not:
        # reach the node centre first and leave it by a complementary half-cell.
        half = RETURN_JUNCTION_ENCODER
        depart = DEFAULT_STRAIGHT_ENCODER - half if post_target is None else post_target
        if not (math.isfinite(half) and 0 < half < DEFAULT_STRAIGHT_ENCODER
                and math.isfinite(depart) and depart > 0):
            raise ValueError("Invalid centred turn distances")
        if not goStraight(target=half, speed=speed, label="TURN_CENTER_APPROACH",
                          use_ground_correction=True,
                          lateral_branches=("LEFT", "RIGHT"),
                          junction_reference_target=DEFAULT_STRAIGHT_ENCODER):
            return False
    if quarter_turn and record_checkpoints:
        reject_checkpoint_run()
    if not encoder_turn(name, targets, left_speed, right_speed):
        return False
    if quarter_turn:
        return goStraight(target=depart, speed=speed, label="POST_TURN",
                          use_ground_correction=POST_TURN_GROUND_CORRECTION,
                          ground_correction_start=TOUR_DEPARTURE_GROUND_DELAY,
                          lateral_branches=("LEFT", "RIGHT"), progress_offset=half,
                          junction_reference_target=DEFAULT_STRAIGHT_ENCODER,
                          turn_trigger=turn_trigger)
    return post_turn_straight(speed, turn_trigger=turn_trigger, post_target=post_target)


def goLeft(speed=MAX_SPEED, turn_trigger=None, post_target=None):
    spin_speed = speed * TURN180_SPEED_RATIO
    return controlled_turn("goLeft", LEFT_TURN_ENCODERS, -spin_speed, spin_speed, speed,
                           turn_trigger=turn_trigger, post_target=post_target)


def goRight(speed=MAX_SPEED, turn_trigger=None, post_target=None):
    spin_speed = speed * TURN180_SPEED_RATIO
    return controlled_turn("goRight", RIGHT_TURN_ENCODERS, spin_speed, -spin_speed, speed,
                           turn_trigger=turn_trigger, post_target=post_target)


def turn180(speed=MAX_SPEED):
    global last_uturn_advance
    start = read_encoders()
    success = controlled_turn("turn180", TURN180_ENCODERS, -speed * TURN180_SPEED_RATIO,
                              speed * TURN180_SPEED_RATIO, speed)
    if success:
        _, _, last_uturn_advance = encoder_delta(start, read_encoders())
    return success

def run_encoder_calibration():
    """Manual measurement between two visually chosen equivalent cell positions."""
    keyboard = robot.getKeyboard()
    keyboard.enable(timestep)
    set_wheel_speeds(0.0, 0.0)
    if not motion_step():
        return
    start = None
    samples = []
    mapping_debug_print("[CAL] Focus the Webots 3D view. W/S: forward/back 1 step; E/D: 5 steps.")
    mapping_debug_print("[CAL] SPACE: mark start/end; R: reset measurements; Q: stop.")
    mapping_debug_print("[CAL] Mark the same relative position in two consecutive cells, with the robot stopped.")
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
            mapping_debug_print("[CAL] Reset")
        if ord(' ') in pressed:
            current = read_encoders()
            if start is None:
                start = current
                mapping_debug_print(f"[CAL START] L={start[0]:.5f} R={start[1]:.5f}")
            else:
                dl, dr, value = encoder_delta(start, current)
                if value > 0:
                    samples.append(value)
                    average = sum(samples) / len(samples)
                    mapping_debug_print(f"[CAL CELL] L={dl:.5f} R={dr:.5f} mean={value:.5f} rad | L-R={dl-dr:+.5f}")
                    mapping_debug_print(f"[CAL TUNE] DEFAULT_STRAIGHT_ENCODER = {average:.5f} "
                          f"(n={len(samples)}, min={min(samples):.5f}, max={max(samples):.5f})")
                else:
                    mapping_debug_print("[CAL] Invalid sample: move forward from start to end.")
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
                    mapping_debug_print(f"[CAL JOG] L={dl:.5f} R={dr:.5f} mean={value:.5f} rad")
                break
    set_wheel_speeds(0.0, 0.0)


# -------------------------------------------------------------
# RETURN TO THE ORIGINAL ROBOT POSITION (known corridors and mapped shortcuts)
# -------------------------------------------------------------
def read_saved_start():
    """Read the single 0 marker using the fixed grid bounds of the export."""
    if start_junction is None:
        raise ValueError("Map origin is unknown")
    with open(MAPPING_FILENAME, encoding="utf-8") as file:
        rows = file.read().splitlines()
    min_x, max_x, min_y, max_y = mapping_bounds()
    if len(rows) != max_y-min_y+1 or any(len(row) != max_x-min_x+1 for row in rows):
        raise ValueError("Invalid map dimensions")
    markers = [(c, r) for r, row in enumerate(rows) for c, value in enumerate(row) if value == "0"]
    if len(markers) != 1:
        raise ValueError("Expected exactly one checkpoint 0")
    col, row = markers[0]
    target = (min_x + col, max_y - row)
    if target != start_junction or target not in midpoint_markers or not junction_links.get(target):
        raise ValueError(f"Checkpoint 0 at {target} is not the recorded start junction")
    return target


def bfs_return_home(start, available_moves, target, used_edges=(), traversed_only=False):
    """Find a known approach facing checkpoint 0 (start junction)."""
    queue = deque([start])
    parent = {start: None}
    while queue:
        state = queue.popleft()
        if (state[:2] in junction_links.get(target, set())
                and step_from_heading(*state) == target):
            return reconstruct_actions(parent, state)
        for action in ACTION_ORDER:
            if (state, action) in used_edges:
                continue
            if available_moves is not None and state == start and action != "TURN180" and action not in available_moves:
                continue
            result = apply_virtual_move(*state, action)
            if result is None:
                continue
            next_state = result[:3]
            if traversed_only and action != "TURN180":
                links = traversed_junction_links.get(result[3], set())
                if state[:2] not in links or next_state[:2] not in links:
                    continue
            # A mapped-only corridor is known, but must never become a
            # compulsory exploration frontier merely to be used on return.
            if (next_state[:2] not in grid_map and next_state[:2] != start_cell
                    and not (not traversed_only and next_state[:2] in mapped_only_cells)):
                continue
            if next_state in parent:
                continue
            parent[next_state] = (state, action)
            queue.append(next_state)
    return None


def return_transition_is_traversed(state, action, result):
    if action == "TURN180":
        return True
    links = traversed_junction_links.get(result[3], set())
    return state[:2] in links and result[:2] in links


def return_shortcut_scan_allows(action):
    """Check a not-yet-driven transition without changing the map."""
    if not RETURN_VERIFY_SHORTCUTS:
        return True
    frames, rolling = junction_scan_frames()
    if frames is None:
        return False
    observed = junction_observations(frames)
    if rolling and action not in observed:
        frames, _ = junction_scan_frames(use_rolling=False)
        if frames is None:
            return False
        observed = junction_observations(frames)
    if DEBUG_MAPPING:
        mapping_debug_print(f"[RETURN SHORTCUT SCAN] planned={action} | observed={sorted(observed)}")
    intersection_log("RETURN", "SHORTCUT_SCAN", step_from_heading(grid_x, grid_y, grid_heading),
                     action, observed=observed, detail=f"confirmed={action in observed}")
    return action in observed


def return_to_start():
    """Return to the saved checkpoint 0 without changing the exported map."""
    global grid_x, grid_y, grid_heading, record_checkpoints
    try:
        target = read_saved_start()
    except (OSError, ValueError) as error:
        set_wheel_speeds(0.0, 0.0)
        mapping_debug_print(f"[RETURN FAILED] {error}; robot stopped.")
        return False
    mapping_debug_print(f"[RETURN START] From ({grid_x}, {grid_y}) to checkpoint 0 at {target}")
    previous_record_checkpoints = record_checkpoints
    record_checkpoints = False
    if (grid_x, grid_y) == target:
        set_wheel_speeds(0.0, 0.0)
        record_checkpoints = previous_record_checkpoints
        mapping_debug_print(f"[RETURN COMPLETE] Already at checkpoint 0 {target}.")
        return True
    state = (grid_x, grid_y, grid_heading)
    # Plan once on the frozen map. A transient camera miss must not select a U-turn.
    plan = bfs_return_home(state, None, target,
                           traversed_only=not RETURN_USE_MAPPED_SHORTCUTS)
    if plan is None:
        mapping_debug_print(f"[RETURN FAILED] No known route from {state}; robot stopped.")
        set_wheel_speeds(0.0, 0.0)
        record_checkpoints = previous_record_checkpoints
        return False
    if DEBUG_MAPPING:
        shortcut_cells = sorted({p[:2] for _, p in plan if p[:2] in mapped_only_cells})
        mapping_debug_print(f"[RETURN PLAN] {len(plan)} movements then final approach to checkpoint 0: {[a for a, _ in plan]}")
        mapping_debug_print(f"[RETURN SHORTCUTS] mapped-only corridors on route: {shortcut_cells}")
    for index, (action, expected) in enumerate(plan, 1):
        state = (grid_x, grid_y, grid_heading)
        # Check the frozen route against the logical pose, not the debug flag.
        result = apply_virtual_move(*state, action)
        if result is None or result[:3] != expected:
            mapping_debug_print(f"[RETURN FAILED] Route mismatch at {state}; robot stopped.")
            set_wheel_speeds(0.0, 0.0)
            record_checkpoints = previous_record_checkpoints
            return False
        return_node = step_from_heading(*state)
        return_expected = [m for m in ("LEFT", "STRAIGHT", "RIGHT")
                           if get_branch_probe_coord(*state, m) in junction_links.get(return_node, set())]
        return_origin = intersection_log("RETURN", "DECISION", return_node, action,
                                         expected=return_expected, destination=expected[:2],
                                         detail=f"route_step={index}/{len(plan)}")
        if not return_transition_is_traversed(state, action, result):
            if not return_shortcut_scan_allows(action):
                set_wheel_speeds(0.0, 0.0)
                record_checkpoints = previous_record_checkpoints
                mapping_debug_print(f"[RETURN FAILED] Untraversed shortcut not confirmed at {state}: {action}; robot stopped.")
                return False
        if DEBUG_MAPPING:
            mapping_debug_print(f"[RETURN STEP {index}/{len(plan)}] {state} -> {action} -> {expected}")
        if action == "STRAIGHT":
            mid = step_from_heading(*state)
            lateral = [m for m in ("LEFT", "RIGHT") if
                       get_branch_probe_coord(*state, m) in junction_links.get(mid, set())]
            distance = first_straight_actual if expected[:2] == start_cell and path_history and path_history[0] == "STRAIGHT" else DEFAULT_STRAIGHT_ENCODER
            success = goStraight(target=distance, label="RETURN_STRAIGHT", lateral_branches=lateral)
        elif action == "LEFT":
            success = goLeft()
        elif action == "RIGHT":
            success = goRight()
        else:
            success = turn180()
        if not success:
            intersection_log("RETURN", "FAILED", return_node, action, origin=return_origin)
            set_wheel_speeds(0.0, 0.0)
            record_checkpoints = previous_record_checkpoints
            mapping_debug_print(f"[RETURN FAILED] {action} interrupted; robot stopped.")
            return False
        grid_x, grid_y, grid_heading = expected
        path_history.append(action)
        intersection_log("RETURN", "DONE", return_node, action, origin=return_origin)
        log_step_status("Return step", f"{action} completed")
    state = (grid_x, grid_y, grid_heading)
    if state[:2] not in junction_links.get(target, set()) or step_from_heading(*state) != target:
        mapping_debug_print(f"[RETURN FAILED] Final approach not aligned with checkpoint 0: {state}")
        set_wheel_speeds(0.0, 0.0)
        record_checkpoints = previous_record_checkpoints
        return False
    distance = RETURN_JUNCTION_ENCODER
    if path_history and path_history[-1] == "TURN180":
        distance -= last_uturn_advance
    if distance <= 0:
        mapping_debug_print("[RETURN FAILED] Invalid final approach distance; robot stopped.")
        set_wheel_speeds(0.0, 0.0)
        record_checkpoints = previous_record_checkpoints
        return False
    if DEBUG_MAPPING:
        mapping_debug_print(f"[RETURN FINAL] checkpoint 0={target} | target={distance:.5f} rad")
    return_origin = intersection_log("RETURN", "DECISION", target, "FINAL_APPROACH",
                                     destination=target, detail=f"target={distance:.4f} rad")
    if not goStraight(target=distance, label="RETURN_TO_START",
                      use_ground_correction=False, lateral_branches=(), stop_at_end=True):
        set_wheel_speeds(0.0, 0.0)
        record_checkpoints = previous_record_checkpoints
        mapping_debug_print("[RETURN FAILED] Final approach interrupted.")
        return False
    grid_x, grid_y = target
    if not stop_and_settle():
        record_checkpoints = previous_record_checkpoints
        return False
    record_checkpoints = previous_record_checkpoints
    intersection_log("RETURN", "DONE", target, "FINAL_APPROACH", origin=return_origin)
    mapping_debug_print(f"[RETURN COMPLETE] Checkpoint 0 at {target} reached (encoder estimate). Robot stopped.")
    return True


# =============================================================
# PHASE 2: EXACT WEIGHTED CLOSED TOUR, FILE EXPORT AND REPLAY
# =============================================================
def read_tour_map(filename=MAPPING_FILENAME):
    """Read the ASCII map; path coordinates are node units relative to 0.

    One node unit is two columns/rows in planning.out. Positive y is north.
    Only explicitly drawn segments become graph edges.
    """
    with open(filename, encoding="utf-8") as file:
        rows = file.read().splitlines()
    if len(rows) != MAPPING_ROWS or any(len(row) != MAPPING_COLS for row in rows):
        raise ValueError("Invalid planning.out dimensions")
    cx, cy = MAPPING_COLS // 2, MAPPING_ROWS // 2
    graph, targets = {}, {}
    def node(col, row):
        return ((col-cx)//2, (cy-row)//2)
    def add_edge(a, b):
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    for r, row in enumerate(rows):
        for c, char in enumerate(row):
            if char == " ":
                continue
            if char in "0123456789":
                if (c-cx)%2 or (r-cy)%2 or char in targets.values():
                    raise ValueError(f"Invalid or duplicate checkpoint {char}")
                p = node(c, r)
                targets[p] = char
                graph.setdefault(p, set())
            elif char == "-" and (c-cx)%2 and not (r-cy)%2 and 0<c<MAPPING_COLS-1:
                add_edge(node(c-1,r), node(c+1,r))
            elif char == "|" and not (c-cx)%2 and (r-cy)%2 and 0<r<MAPPING_ROWS-1:
                add_edge(node(c,r-1), node(c,r+1))
            else:
                raise ValueError(f"Invalid map symbol {char!r} at row {r}, column {c}")
    if targets.get((0,0)) != "0":
        raise ValueError("Checkpoint 0 must be at the map centre")
    return graph, targets


def tour_heading(a, b):
    delta = (b[0]-a[0], b[1]-a[1])
    return {(0,1):0, (1,0):1, (0,-1):2, (-1,0):3}[delta]


def tour_transition_cost(old_h, new_h, departure=False):
    """Integer hundredths of the relative move costs in the user's slide.

    A 180-degree in-place turn is additional to the distance travelled.
    At the start centre, a 90-degree spin is estimated as half a U-turn.
    The first and last half corridors together count as one straight move.
    """
    rotation = (new_h-old_h)%4
    if rotation == 0:
        return TOUR_COST_STRAIGHT
    if rotation == 2:
        return TOUR_COST_STRAIGHT + TOUR_COST_UTURN
    if departure:
        return TOUR_COST_STRAIGHT + TOUR_COST_START_SPIN90
    return TOUR_COST_TURN


def tour_reachable(graph, start=(0,0)):
    seen = {start}
    queue = deque([start])
    while queue:
        for nxt in graph.get(queue.popleft(), ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def optimal_checkpoint_tour(graph, targets, initial_heading):
    """Dijkstra on (node, heading, visited-target bit mask), not greedy TSP.

    BFS first validates connectivity. Entering a target sets its bit even
    if it was not the intended next target. A goal must return to 0 with
    every bit set. Positive costs ensure a globally minimum modelled cost.
    """
    start = (0,0)
    if start not in graph or targets.get(start) != "0" or initial_heading not in range(4):
        raise ValueError("Invalid tour start")
    if set(targets)-tour_reachable(graph, start):
        raise ValueError(f"Unreachable checkpoints: {sorted(set(targets)-tour_reachable(graph,start))}")
    bits = {p:1<<i for i,p in enumerate(sorted(targets))}
    full = (1<<len(bits))-1
    initial = (start, initial_heading, bits[start])
    serial = count()
    queue = [(0, 0, next(serial), initial)]
    best = {initial:(0,0)}
    parent = {initial:None}
    while queue:
        cost, steps, _, state = heappop(queue)
        if best[state] != (cost,steps):
            continue
        p,h,mask = state
        if p == start and mask == full:
            route = []
            while state is not None:
                route.append(state[0])
                state = parent[state]
            return list(reversed(route)), cost
        for nxt in sorted(graph.get(p, ())):
            nh = tour_heading(p,nxt)
            ns = (nxt,nh,mask|bits.get(nxt,0))
            score = (cost+tour_transition_cost(h,nh,departure=state==initial),steps+1)
            if ns not in best or score < best[ns]:
                best[ns] = score
                parent[ns] = state
                heappush(queue, (*score,next(serial),ns))
    raise ValueError("No closed tour covering all checkpoints")


def validate_tour(route, graph, targets):
    if not route or route[0] != (0,0) or route[-1] != (0,0):
        raise ValueError("The path must start and finish at checkpoint 0")
    if set(targets)-set(route):
        raise ValueError("The path does not visit every checkpoint")
    if any(p not in graph for p in route):
        raise ValueError("Unknown node in path")
    for a,b in zip(route,route[1:]):
        if b not in graph.get(a,set()):
            raise ValueError(f"Invalid path segment {a} -> {b}")


def write_checkpoint_path(route, graph, targets, filename=TOUR_PATH_FILENAME):
    validate_tour(route,graph,targets)
    # No line numbering. Annotate each occurrence of a checkpoint, including 0.
    lines = [f"{x} {y}" + (f"  # {targets[(x,y)]}" if (x,y) in targets else "")
             for x,y in route]
    temp = filename+".tmp"
    try:
        with open(temp,"w",encoding="utf-8",newline="\n") as file:
            file.write("\n".join(lines)+"\n")
        os.replace(temp,filename)
    finally:
        if os.path.exists(temp):
            os.remove(temp)


def read_checkpoint_path(graph, targets, filename=TOUR_PATH_FILENAME):
    route = []
    with open(filename,encoding="utf-8") as file:
        for i,line in enumerate(file,1):
            words, sep, comment = line.partition("#")
            parts = words.split()
            if len(parts)!=2:
                raise ValueError(f"Invalid coordinates on path line {i}")
            p = tuple(map(int,parts))
            expected = targets.get(p)
            if (sep and comment.strip()!=expected) or (not sep and expected is not None):
                raise ValueError(f"Wrong checkpoint annotation on path line {i}")
            route.append(p)
    validate_tour(route,graph,targets)
    return route


def tour_internal_node(p):
    return (start_junction[0]+2*p[0],start_junction[1]+2*p[1])


def tour_spin(new_heading):
    """Rotate at a node centre, with NO post-turn translation."""
    global grid_heading
    change = (new_heading-grid_heading)%4
    if change == 0:
        return True
    # Both 90 and 180 degree spins use the same basic angle calibration.
    factor = 1.0 if change == 2 else (-0.5 if change == 1 else 0.5)
    targets = tuple(v*factor for v in TURN180_ENCODERS)
    speed = MAX_SPEED*TURN180_SPEED_RATIO
    speeds = tuple(math.copysign(speed,v) for v in targets)
    if not encoder_turn("TOUR_CENTER_SPIN",targets,*speeds):
        return False
    grid_heading = new_heading
    return True


def tour_ground_snapshot():
    return (gs_left.getValue(), gs_center.getValue(), gs_right.getValue())


def tour_ground_centred(values):
    l, c, r = values
    return (all(math.isfinite(v) for v in values)
            and c < GROUND_BLACK_THRESHOLD
            and l >= GROUND_BLACK_THRESHOLD and r >= GROUND_BLACK_THRESHOLD)


def tour_scan_observed(use_rolling=True):
    frames, rolling = junction_scan_frames(use_rolling=use_rolling)
    if frames is None:
        return None
    debug_print(f"[TOUR SCAN MODE] {'ROLLING' if rolling else 'STATIONARY'}")
    return junction_observations(frames, side_scan_rows=TOUR_TURN_SCAN_ROWS)


def tour_probe_to(origin, target_offset):
    """Small signed displacement on an already centred line, never a full cell.

    Return measured signed offset after settling, or None on loss of the
    line/timeout. Negative offsets mean reversing along the incoming line.
    No logical pose or map mutation occurs here.
    """
    _, _, initial = encoder_delta(origin, read_encoders())
    if not math.isfinite(initial) or abs(initial) > TOUR_SCAN_PROBE_ENCODER + 0.06:
        return None
    if not tour_ground_centred(tour_ground_snapshot()):
        return None
    if abs(target_offset - initial) < 1e-6:
        return initial
    direction = 1 if target_offset > initial else -1
    max_steps = max(1, int(3000 / timestep))
    for _ in range(max_steps):
        _, _, offset = encoder_delta(origin, read_encoders())
        if (not math.isfinite(offset) or abs(offset) > TOUR_SCAN_PROBE_ENCODER + 0.06
                or not tour_ground_centred(tour_ground_snapshot())):
            stop_and_settle()
            return None
        if direction * (target_offset-offset) <= 0:
            if not stop_and_settle():
                return None
            _, _, actual = encoder_delta(origin, read_encoders())
            # Bound quantization/settling overshoot as well.
            if (not math.isfinite(actual) or abs(actual) > TOUR_SCAN_PROBE_ENCODER + 0.06
                    or not tour_ground_centred(tour_ground_snapshot())):
                return None
            return actual
        set_wheel_speeds(direction*TOUR_SCAN_PROBE_SPEED, direction*TOUR_SCAN_PROBE_SPEED)
        if not motion_step():
            set_wheel_speeds(0.0,0.0)
            return None
    stop_and_settle()
    return None


def tour_scan_allows(action, node, expected):
    """Use the mapping camera scan without changing the saved route or map.

    Return (confirmed, signed straight offset, observed directions). Only a
    centred straight with empty scans may use a bounded longitudinal probe.
    Turns retain the original calibrated approach and arc.
    """
    if not TOUR_VERIFY_CAMERA:
        return True, 0.0, set()
    observed = set()
    seen = set()
    for attempt in range(1 + TOUR_CAMERA_RETRY_SCANS):
        # A confirmed rolling scan does not stop or advance the simulator.
        # On disagreement only, retry with fresh stationary frames.
        scan = tour_scan_observed(use_rolling=(attempt == 0))
        if scan is None:
            return False, 0.0, observed
        observed = scan
        seen.update(scan)
        debug_print(f"[TOUR SCAN] node={node} | planned={action} | expected={sorted(expected)} | "
              f"observed={sorted(scan)} | attempt={attempt+1}")
        if action in scan:
            if scan != set(expected):
                debug_print(f"[TOUR SCAN DIFFERENCE] node={node} | missing={sorted(set(expected)-scan)} | "
                      f"extra={sorted(scan-set(expected))}")
            return True, 0.0, scan
    values = tour_ground_snapshot()
    debug_print(f"[TOUR SCAN MISS] node={node} | pose=({grid_x}, {grid_y}, {HEADING_NAMES[grid_heading]}) | "
          f"planned={action} | observed={sorted(seen)} | L={values[0]:.1f} C={values[1]:.1f} R={values[2]:.1f}")
    if (TOUR_SCAN_RECOVERY and action == "STRAIGHT" and not seen
            and tour_ground_centred(values)
            and 0 < TOUR_SCAN_PROBE_INCREMENT <= TOUR_SCAN_PROBE_ENCODER <= 0.75
            and 0 < TOUR_SCAN_PROBE_SPEED <= 1.0):
        origin = read_encoders()
        count_steps = math.ceil(TOUR_SCAN_PROBE_ENCODER / TOUR_SCAN_PROBE_INCREMENT)
        offsets = [sign * min(i * TOUR_SCAN_PROBE_INCREMENT, TOUR_SCAN_PROBE_ENCODER)
                   for sign in (1, -1) for i in range(1, count_steps+1)]
        for target in offsets:
            actual = tour_probe_to(origin, target)
            if actual is None:
                debug_print("[TOUR STOP] Scan probe lost centred line or exceeded limit")
                return False, 0.0, observed
            scan = tour_scan_observed(use_rolling=False)
            if scan is None:
                return False, 0.0, observed
            observed = scan
            debug_print(f"[TOUR SCAN PROBE] node={node} | offset={actual:+.4f} rad | observed={sorted(scan)}")
            if action in scan and tour_ground_centred(tour_ground_snapshot()):
                _, _, actual = encoder_delta(origin, read_encoders())
                if not math.isfinite(actual) or abs(actual) > TOUR_SCAN_PROBE_ENCODER + 0.06:
                    return False, 0.0, observed
                debug_print(f"[TOUR SCAN RECOVERED] node={node} | offset={actual:+.4f} rad")
                return True, actual, scan
            if scan or not tour_ground_centred(tour_ground_snapshot()):
                break
    debug_print(f"[TOUR STOP] Planned {action} not confirmed by camera | node={node} | observed={sorted(observed)}")
    return False, 0.0, observed


def execute_checkpoint_path(route, graph, targets):
    """Replay the saved node list using the existing corridor-midpoint model.

    Start/end and reversals explicitly reach the node centre. Ordinary
    junctions use straight moves and node-centred quarter turns, from corridor
    midpoint to corridor midpoint. The map and checkpoint IDs are frozen.
    The file determines actions in advance. The mapping camera triggers
    90-degree turns on their approach and confirms straight traversals.
    """
    global grid_x,grid_y,grid_heading,record_checkpoints
    validate_tour(route,graph,targets)
    if (grid_x,grid_y) != start_junction:
        raise ValueError("Robot has not returned to checkpoint 0")
    if not (0 < RETURN_JUNCTION_ENCODER < DEFAULT_STRAIGHT_ENCODER):
        raise ValueError("Invalid half-corridor calibration")
    previous_record = record_checkpoints
    record_checkpoints = False
    visited = set()
    half = RETURN_JUNCTION_ENCODER
    # Use the complementary distance for departure in every phase.
    depart = DEFAULT_STRAIGHT_ENCODER-half
    def mark(p):
        if p in targets:
            visited.add(p)
            debug_print(f"[TOUR CHECKPOINT] #{targets[p]} | node={p} | {len(visited)}/{len(targets)} (encoder estimate)")
    def lateral_at(p, heading):
        # Frozen-map branches are retained even on a camera false negative.
        return [action for action, dh in (("LEFT", -1), ("RIGHT", 1))
                if step_from_heading(*p, (heading + dh) % 4) in graph[p]]
    def next_turn(index, incoming_heading, nominal, phase, offset=0.0):
        # The upcoming action belongs to the NEXT route node, never the
        # intersection currently being crossed by the straight/arc primitive.
        if not TOUR_VERIFY_CAMERA or index >= len(route)-1:
            return None
        p = route[index]
        change = (tour_heading(p, route[index+1])-incoming_heading) % 4
        if change not in (1, 3):
            return None
        # Start scanning after the existing lateral-junction masking window.
        # For a departure, half of that full-cell distance is already behind
        # us; for a post-turn exit, apply the same fraction to the short exit.
        reference = nominal if phase == "POST_TURN" else DEFAULT_STRAIGHT_ENCODER
        earliest = max(0.0, JUNCTION_GROUND_OFF_END * reference - offset)
        return TourTurnTrigger(p, "RIGHT" if change == 1 else "LEFT", earliest, nominal)
    def half_move(distance,label,p,turn_trigger=None):
        leaving_node = label in ("TOUR_DEPARTURE", "TOUR_REVERSAL_EXIT")
        return goStraight(target=distance, label=label, use_ground_correction=True,
                          ground_correction_start=TOUR_DEPARTURE_GROUND_DELAY if leaving_node else 0.0,
                          lateral_branches=lateral_at(p,grid_heading),
                          progress_offset=half if leaving_node else 0.0,
                          junction_reference_target=DEFAULT_STRAIGHT_ENCODER,
                          stop_at_end=not leaving_node, turn_trigger=turn_trigger)
    try:
        mark(route[0])
        intersection_log("PLANNING", "START", start_junction, "DEPARTURE" if len(route)>1 else "FINISH",
                         detail=f"route_node={route[0]} | route_step=0/{len(route)-1}")
        if len(route)==1:
            return stop_and_settle()
        first_h = tour_heading(route[0],route[1])
        first_depart = depart
        incoming_trigger = next_turn(1, first_h, first_depart, "DEPARTURE", offset=half)
        if not tour_spin(first_h) or not half_move(first_depart,"TOUR_DEPARTURE",route[0], incoming_trigger):
            return False
        grid_x,grid_y = step_from_heading(*start_junction,first_h)
        for i in range(1,len(route)):
            p = route[i]
            center = tour_internal_node(p)
            if step_from_heading(grid_x,grid_y,grid_heading)!=center:
                raise ValueError(f"Route/pose mismatch at {p}")
            debug_print(f"[TOUR STEP {i}/{len(route)-1}] node={p} heading={HEADING_NAMES[grid_heading]}")
            if i==len(route)-1:
                tour_origin = intersection_log("PLANNING", "DECISION", center, "FINAL_APPROACH",
                                               destination=center, detail=f"route_node={p} | route_step={i}/{len(route)-1} | target={half:.4f} rad")
                if not half_move(half,"TOUR_FINAL_APPROACH",p):
                    intersection_log("PLANNING", "FAILED", center, "FINAL_APPROACH", origin=tour_origin)
                    return False
                grid_x,grid_y = center
                mark(p)
                intersection_log("PLANNING", "DONE", center, "FINAL_APPROACH", origin=tour_origin)
                break
            next_h = tour_heading(p,route[i+1])
            rotation = (next_h-grid_heading)%4
            if rotation==2:
                action = "TURN180"
                tour_origin = intersection_log("PLANNING", "DECISION", center, action,
                                               destination=step_from_heading(*center,next_h),
                                               detail=f"route_node={p} | route_step={i}/{len(route)-1}")
                # Unlike exploration's corridor U-turn, actually reach the
                # dead-end node before reversing, so its target is visited.
                if not half_move(half,"TOUR_REVERSAL_APPROACH",p):
                    intersection_log("PLANNING", "FAILED", center, action, origin=tour_origin)
                    return False
                grid_x,grid_y = center
                mark(p)
                exit_distance = depart
                outgoing_trigger = next_turn(i+1, next_h, exit_distance, "DEPARTURE", offset=half)
                if not tour_spin(next_h) or not half_move(exit_distance,"TOUR_REVERSAL_EXIT",p, outgoing_trigger):
                    intersection_log("PLANNING", "FAILED", center, action, origin=tour_origin)
                    return False
            else:
                action = {0:"STRAIGHT",1:"RIGHT",3:"LEFT"}[rotation]
                expected = {a for a, dh in (("STRAIGHT", 0), ("LEFT", -1), ("RIGHT", 1))
                            if step_from_heading(*p, (grid_heading + dh) % 4) in graph[p]}
                if TOUR_VERIFY_CAMERA and action in ("LEFT", "RIGHT"):
                    if (incoming_trigger is None or not incoming_trigger.confirmed
                            or incoming_trigger.node != p or incoming_trigger.action != action):
                        debug_print(f"[TOUR STOP] Missing live camera trigger for {action} at {p}")
                        return False
                    # The approach has already seen the planned direction.
                    # No new scan, settling step, or fixed-distance finish.
                    offset, observed = 0.0, incoming_trigger.observed
                    debug_print(f"[TOUR TURN EXECUTE] node={p} | action={action} | "
                                f"trigger_distance={incoming_trigger.distance:.4f} rad")
                else:
                    confirmed, offset, observed = tour_scan_allows(action, p, expected)
                    if not confirmed:
                        return False
                tour_origin = intersection_log("PLANNING", "DECISION", center, action,
                                               observed=observed if TOUR_VERIFY_CAMERA else None,
                                               expected=expected, destination=step_from_heading(*center,next_h),
                                               detail=f"route_node={p} | route_step={i}/{len(route)-1}")
                if action=="STRAIGHT":
                    # Do not steer toward a visible branch during straight
                    # traversal, even if it is absent from the saved map.
                    lateral = set(lateral_at(p,grid_heading)) | (observed & {"LEFT", "RIGHT"})
                    distance = DEFAULT_STRAIGHT_ENCODER-offset
                    outgoing_trigger = next_turn(i+1, next_h, distance, "STRAIGHT", offset=offset)
                    ok = goStraight(target=distance,label="TOUR_STRAIGHT",
                                    use_ground_correction=True,
                                    lateral_branches=sorted(lateral), progress_offset=offset,
                                    junction_reference_target=DEFAULT_STRAIGHT_ENCODER,
                                    turn_trigger=outgoing_trigger)
                else:
                    exit_distance = depart
                    outgoing_trigger = next_turn(i+1, next_h, exit_distance, "POST_TURN")
                    ok = (goLeft(turn_trigger=outgoing_trigger, post_target=exit_distance) if action=="LEFT"
                          else goRight(turn_trigger=outgoing_trigger, post_target=exit_distance))
                if not ok:
                    intersection_log("PLANNING", "FAILED", center, action, origin=tour_origin)
                    return False
                mark(p)
            incoming_trigger = outgoing_trigger
            grid_heading = next_h
            grid_x,grid_y = step_from_heading(*center,next_h)
            intersection_log("PLANNING", "DONE", center, action, origin=tour_origin)
        return (visited==set(targets) and (grid_x,grid_y)==start_junction and stop_and_settle())
    finally:
        set_wheel_speeds(0.0,0.0)
        record_checkpoints = previous_record


def run_checkpoint_tour():
    """Called only after complete mapping and successful return to start."""
    global _debug_phase
    previous_debug_phase = _debug_phase
    _debug_phase = "PLANNING"
    try:
        _, outside, inconsistent = render_mapping_grid()
        if outside or inconsistent:
            raise ValueError("Map is truncated or contains inconsistent checkpoints")
        graph,targets = read_tour_map()
        expected = {((x-start_junction[0])//2,(y-start_junction[1])//2):d
                    for (x,y),d in checkpoint_cells.items()}
        if expected!=targets:
            raise ValueError("Saved map does not contain all recorded checkpoints")
        route,cost = optimal_checkpoint_tour(graph,targets,grid_heading)
        write_checkpoint_path(route,graph,targets)
        debug_print(f"[TOUR PLAN] {len(route)-1} segments | {len(targets)} checkpoints | weighted cost={cost/100:.2f}")
        debug_print(f"[TOUR EXPORT] {os.path.abspath(TOUR_PATH_FILENAME)}")
        if not EXECUTE_CHECKPOINT_TOUR:
            debug_print("[TOUR] Execution disabled; robot stays at checkpoint 0.")
            return True
        loaded = read_checkpoint_path(graph,targets)
        if loaded != route:
            raise ValueError("Saved path differs from the computed path")
        debug_print(f"[TOUR START] Executing coordinates read from planning.path | ground sensors + encoders | camera verification {'ON' if TOUR_VERIFY_CAMERA else 'OFF'}")
        ok = execute_checkpoint_path(loaded,graph,targets)
        debug_print("[TOUR COMPLETE] All recorded checkpoints visited; back at 0 (encoder estimate)." if ok else "[TOUR FAILED] Motion, camera or route execution failed; robot stopped.")
        return ok
    except (OSError,ValueError,KeyError) as error:
        debug_print(f"[TOUR FAILED] {error}; robot stopped.")
        return False
    finally:
        try:
            set_wheel_speeds(0.0,0.0)
        finally:
            _debug_phase = previous_debug_phase


def save_path():
    """Best path for what is known now, so a .path file always exists."""
    try:
        graph, targets = read_tour_map()
        reachable = tour_reachable(graph)
        targets = {p: d for p, d in targets.items() if p in reachable}
        route, _ = optimal_checkpoint_tour(graph, targets, grid_heading)
        write_checkpoint_path(route, graph, targets)
    except (OSError, ValueError, KeyError) as error:
        planning_debug_print(f"[PATH] Not written: {error}")


def save_results():
    """Export the map and the path."""
    resolve_checkpoint_ids()
    export_map_to_txt(MAPPING_FILENAME, allow_partial=True)
    try:  # same map with the original name too
        with open(MAPPING_FILENAME) as source, open("planning.out", "w") as copy:
            copy.write(source.read())
    except OSError as error:
        planning_debug_print(f"[MAP] planning.out not written: {error}")
    save_path()


def scan_start_node():
    """Turn around on the start node and read which of its four lines exist.

    The ground sensors sit 3 cm ahead of the robot centre, so the centre one is
    black only if there is a line in that direction. Without this, a start node
    with no line to the East stopped the robot at once, and the other lines of
    the start node were never seen."""
    open_headings = set()
    for _ in range(20):  # the supervisor puts the robot in place during the first steps
        if not motion_step():
            return open_headings
    for i in range(4):
        if not stop_and_settle():
            return open_headings
        if gs_center.getValue() < GROUND_BLACK_THRESHOLD:
            open_headings.add((INITIAL_GRID_HEADING + i) % 4)
        spin = MAX_SPEED * TURN180_SPEED_RATIO
        if not encoder_turn("START_SCAN", RIGHT_TURN_ENCODERS, spin, -spin):
            return open_headings
    return open_headings


def leave_start_node():
    """First movement: from the centre of the start node along an existing line."""
    global grid_x, grid_y, grid_heading, start_cell, is_first_movement, first_straight_actual
    open_headings = scan_start_node()
    mapping_debug_print(f"[START SCAN] lines: {[HEADING_NAMES[h] for h in sorted(open_headings)]}")
    if not open_headings:
        return True  # nothing seen: go on with the normal camera scan
    node = step_from_heading(grid_x, grid_y, grid_heading)
    heading = next(h for h in ((INITIAL_GRID_HEADING + k) % 4 for k in (0, 1, 3, 2)) if h in open_headings)
    turn = (heading - grid_heading) % 4
    if turn and not tour_spin(heading):
        return False
    back = (heading + 2) % 4
    grid_heading = heading
    grid_x, grid_y = start_cell = step_from_heading(*node, back)
    moves = ["STRAIGHT"] + [m for m, d in (("LEFT", -1), ("RIGHT", 1)) if (heading + d) % 4 in open_headings]
    record_branch_information(moves)
    is_first_movement = False
    path_history.append("STRAIGHT")
    origin = read_encoders()
    if not goStraight(target=FIRST_STRAIGHT_ENCODER, label="FIRST_STRAIGHT", lateral_branches=moves[1:]):
        return False
    _, _, first_straight_actual = encoder_delta(origin, read_encoders())
    behind = start_cell
    move_on_grid("STRAIGHT")
    start_cell = None  # from here on every cell is an ordinary one
    if back in open_headings:
        export_open_links.add((node, behind))
        frontier_cells.add(behind)
        blocked_cells.discard(behind)
    else:
        junction_links[node].discard(behind)
        traversed_junction_links[node].discard(behind)
        blocked_cells.add(behind)
    commit_motion_checkpoint((grid_x, grid_y))
    export_map_to_txt(MAPPING_FILENAME)
    return True


def finish_exploration(complete, reason):
    """Export then return even after a bounded exploration failure, if pose is known."""
    if not stop_and_settle():
        return
    status = "COMPLETE" if complete else "INCOMPLETE"
    mapping_debug_print(f"[MAPPING {status}] {reason} | Remaining frontiers: {sorted(frontier_cells)}")
    resolve_checkpoint_ids()
    missing = sorted(set(CHECKPOINT_COLOR_IDS.values()) - set(checkpoint_cells.values()))
    unresolved = sorted(set(checkpoint_candidates) - set(checkpoint_cells))
    if missing or unresolved:
        mapping_debug_print(f"[CHECKPOINT ID SUMMARY] missing IDs={missing} | unresolved nodes={unresolved}")
    saved = export_map_to_txt(MAPPING_FILENAME, allow_partial=True)
    save_path()
    if RETURN_TO_START and (complete or RETURN_ON_INCOMPLETE):
        if saved and start_junction is not None:
            mapping_debug_print("[RETURN REQUESTED] Returning to checkpoint 0 using the known map.")
            returned = return_to_start()
            if returned and PLAN_CHECKPOINT_TOUR and complete:
                run_checkpoint_tour()
            elif PLAN_CHECKPOINT_TOUR:
                planning_debug_print("[TOUR SKIPPED] Complete mapping and successful return required.")
        else:
            mapping_debug_print("[RETURN FAILED] Map could not be saved or checkpoint 0 is unknown.")
    else:
        mapping_debug_print("[STOP] Return disabled for this mapping status.")
    set_wheel_speeds(0.0, 0.0)


# -------------------------------------------------------------
# MAIN LOOP: EXPLORATION ALGORITHM (TRÉMAUX)
# -------------------------------------------------------------
if CALIBRATION_MODE:
    run_encoder_calibration()
    raise SystemExit(0)

# Two stationary warm-up steps, as before. Subsequent steps are owned by
# the movement/scan functions, not by the decision loop.
if not motion_step() or not motion_step():
    raise SystemExit(0)

started = leave_start_node()

while started:

    # 1. Update current cell (cell (0,0) is ignored)
    frontier_cells.discard((grid_x, grid_y))
    if (grid_x, grid_y) != start_cell and (grid_x, grid_y) not in grid_map:
        grid_map[(grid_x, grid_y)] = 1
    # elif grid_map[(grid_x, grid_y)] < 999:
    #     grid_map[(grid_x, grid_y)] += 1

    log_step_status("Decision making", "Analyzing the next intersection")

    # 2. Confirm the next junction using the last three moving frames.
    # No extra simulation step or braking at a normal intersection.
    checkpoint_approach_node = step_from_heading(grid_x, grid_y, grid_heading)
    frames, rolling = junction_scan_frames()
    if frames is None:
        break
    vote_target_colour(checkpoint_approach_node, frames)
    observed = junction_observations(frames)
    if rolling and not observed:
        # A genuine dead end or a missed scan still requires the existing
        # stationary confirmation (including the ground-colour samples).
        frames, rolling = junction_scan_frames(use_rolling=False)
        if frames is None:
            break
        observed = junction_observations(frames)
    debug_print(f"[MAPPING SCAN MODE] {'ROLLING' if rolling else 'STATIONARY'}")
    checkpoint_approach_frames = frames if CHECKPOINT_RGB_ENABLED and record_checkpoints else []
    available_moves = [m for m in ACTION_ORDER if m in observed]
    record_branch_information(available_moves)
    if checkpoint_approach_node in checkpoint_candidates and checkpoint_approach_node not in checkpoint_cells:
        record_checkpoint_rgb(checkpoint_approach_node, checkpoint_approach_frames, "REVISIT_SCAN")
    # The terminal patch can be visible while stopped but outside the prior
    # turn's junction window. Save it before any U-turn or exploration finish.
    if confirm_dead_end_checkpoint(available_moves):
        export_map_to_txt(MAPPING_FILENAME)
    debug_print(f"  -> Physically open paths: {available_moves}")
    log_step_status("Scan complete", f"Available paths: {available_moves} | Frontiers: {len(frontier_cells)}")

    pending_junction_visit = needs_current_junction_visit(available_moves)
    if not frontier_cells and not pending_junction_visit:
        complete = start_junction is not None and not scan_conflicts
        intersection_log("MAPPING", "END_SCAN", checkpoint_approach_node, "FINISH",
                         observed=available_moves, detail=f"frontiers={len(frontier_cells)} | complete={complete}")
        finish_exploration(complete, "No known frontiers remain" if complete else f"Unresolved scan conflicts: {sorted(scan_conflicts)}")
        break

    state = (grid_x, grid_y, grid_heading)
    recent_uturn = bool(path_history and path_history[-1] == "TURN180")
    candidates = [m for m in available_moves if state_action_attempts.get((state, m), 0) < MAX_STATE_ACTION_REPEATS]
    unvisited = [m for m in candidates if get_target_coord(*state, m) in frontier_cells]
    chosen_move = unvisited[0] if unvisited else None
    if PREFER_CURRENT_HEADING and len(unvisited) > 1:
        debug_print(f"[HEADING PRIORITY] Equal local distance | candidates={unvisited} | selected={chosen_move}")
    if chosen_move is None and pending_junction_visit and candidates:
        # Cross a newly observed junction at least once for ground checkpoint
        # sensing, even if all its outgoing corridors are already mapped.
        chosen_move = min(candidates, key=lambda m: get_target_coord(*state, m) in mapped_only_cells)
        debug_print(f"[MAP] First physical visit of junction; taking {chosen_move}")
    if chosen_move is None:
        chosen_move = plan_to_nearest_frontier(candidates)
        if chosen_move == "TURN180" and (recent_uturn or state_action_attempts.get((state, chosen_move), 0) >= MAX_STATE_ACTION_REPEATS):
            chosen_move = None
    if chosen_move is None:
        # Bounded recovery: follow an actually observed branch, even if visited.
        # No repeated in-place U-turns; no false claim that unreachable = finished.
        if candidates:
            chosen_move = min(candidates, key=lambda m: (get_target_coord(*state, m) in mapped_only_cells, grid_map.get(get_target_coord(*state, m), 0)))
            debug_print(f"[RECOVERY] BFS unavailable; trying observed branch {chosen_move}")
        elif not recent_uturn and state_action_attempts.get((state, "TURN180"), 0) < MAX_STATE_ACTION_REPEATS:
            chosen_move = "TURN180"
        else:
            intersection_log("MAPPING", "END_SCAN", checkpoint_approach_node, "NO_ACTION",
                             observed=available_moves, detail=f"frontiers={len(frontier_cells)}")
            finish_exploration(False, "No safe new exploration action")
            break
    state_action_attempts[(state, chosen_move)] = state_action_attempts.get((state, chosen_move), 0) + 1

    # 3. Validation and Recording
    debug_print(f"\n>>> FINAL DECISION: '{chosen_move}'")
    intersection_node = checkpoint_approach_node
    intersection_origin = intersection_log(
        "MAPPING", "DECISION", intersection_node, chosen_move, observed=available_moves,
        destination=get_target_coord(grid_x, grid_y, grid_heading, chosen_move),
        detail=f"frontiers={len(frontier_cells)} | scan={'ROLLING' if rolling else 'STATIONARY'}")
    path_history.append(chosen_move)

    # 4. Execute physical movement; commit logical pose only after success.
    reset_motion_checkpoint_samples()
    if chosen_move != "TURN180":
        arrival_heading = (grid_heading + {"LEFT": -1, "RIGHT": 1, "STRAIGHT": 0}[chosen_move]) % 4
        dead_end_rgb_target = step_from_heading(*get_target_coord(grid_x, grid_y, grid_heading, chosen_move), arrival_heading)
    if chosen_move == "STRAIGHT":
        if is_first_movement:
            target = FIRST_STRAIGHT_ENCODER
            label = "FIRST_STRAIGHT"
        else:
            target = DEFAULT_STRAIGHT_ENCODER
            # Keep diagnostic labels; both use the same distance.
            label = ("CONSECUTIVE_STRAIGHT" if len(path_history) >= 2
                     and path_history[-2] == "STRAIGHT" else "STRAIGHT_AFTER_TURN")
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
        first_start = read_encoders() if label == "FIRST_STRAIGHT" else None
        success = goStraight(target=target, label=label, lateral_branches=lateral_branches)
        if success and first_start is not None:
            _, _, first_straight_actual = encoder_delta(first_start, read_encoders())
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
        intersection_log("MAPPING", "FAILED", intersection_node, chosen_move,
                         origin=intersection_origin, detail="logical_destination_not_confirmed")
        set_wheel_speeds(0.0, 0.0)
        log_step_status("Movement failed", f"{chosen_move} interrupted; logical destination is not confirmed")
        export_map_to_txt(MAPPING_FILENAME)
        mapping_debug_print("[MAPPING INCOMPLETE] Movement failed; robot stopped.")
        break
    move_on_grid(chosen_move)
    if chosen_move != "TURN180":
        dead_end_arrival_state = (grid_x, grid_y, grid_heading)
    else:
        dead_end_arrival_samples.clear()
        dead_end_arrival_state = None
    commit_motion_checkpoint((grid_x, grid_y))
    intersection_log("MAPPING", "DONE", intersection_node, chosen_move, origin=intersection_origin)
    log_step_status("Movement complete", f"{chosen_move} completed | Estimated logical pose")
    save_results()

# Save the files and end the controller: the supervisor takes the moment the
# controller ends as the finishing time.
set_wheel_speeds(0.0, 0.0)
save_results()
mapping_debug_print("[C4 END]")
robot.step(timestep)  # apply the stop command
