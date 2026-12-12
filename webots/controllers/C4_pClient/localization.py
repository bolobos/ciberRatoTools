"""C4 localization: (x, y, theta) WITHOUT GPS.

Sensors used
  * wheel encoders  -> odometry (prediction step of an EKF)
  * compass         -> absolute heading (EKF update)
  * ground sensors  -> the maze lines lie on a grid of 0.15 m, so whenever a
                       ground sensor sees black, its point on the floor must
                       be on a grid line x = i*CELL or y = j*CELL (EKF update)

Frame
  The start node is the origin (0, 0). The axes are the world axes given by
  the compass (theta = 0 points east / +x). Maze nodes are at multiples of
  CELL in this frame, exactly like the GPS-snapped grid used in C3.

GPS
  GPS is NOT used by the estimator. It is only read when DEBUG_GPS is True
  (development: to measure the error and to calibrate wheel radius / axle).
  The final agent runs with DEBUG_GPS = False and the world has no GPS.

Usage (Webots):
    loc = WebotsLocalizer(robot, timestep)      # enables its own devices
    while robot.step(timestep) != -1:
        if not loc.update():                    # False while starting up
            continue
        x, y, th = loc.x, loc.y, loc.th
    loc.close()                                 # prints the error summary

The EKF itself (class EKFLocalizer) gets plain numbers, so the same code runs
in the offline simulator (tools/sim_localization.py).
"""

import math
import random

# ---------------------------------------------------------------------------
# Switches
# ---------------------------------------------------------------------------
DEBUG_GPS = False           # True only while developing (add "GPS { }" to the
                            # turretSlot of the world). Never needed to run.
LOG_FILE = "localization_log.csv"   # written only when DEBUG_GPS is True
EXTRA_NOISE = 0.0           # >0 adds artificial noise to encoders/compass to
                            # test robustness (e.g. 0.03 = 3 %). Keep 0.

# ---------------------------------------------------------------------------
# Robot / maze geometry
# ---------------------------------------------------------------------------
CELL = 0.15
WHEEL_RADIUS = 0.0200       # FIX: was 0.0205; DEBUG_GPS calibration on 23 maps
                            # gave 0.0200 (2.5 % along-track drift before)
AXLE_LENGTH = 0.052         # calibrate with DEBUG_GPS (summary prints it)
GPS_OFFSET = 0.0095         # GPS sits 9.5 mm behind the robot centre
LINE_HALF = 0.0045          # lines are 0.009 m wide

# ground sensors (E-puckGroundSensors.proto, slot at x = 0.03):
# gs0 left, gs1 centre, gs2 right, in the robot frame (x forward, y left)
GROUND_POS = [(0.03, 0.01), (0.03, 0.0), (0.03, -0.01)]
GROUND_DARK = 600           # reading below this = black line

# ---------------------------------------------------------------------------
# Filter tuning
# ---------------------------------------------------------------------------
ODO_NOISE = 0.02            # wheel travel std = ODO_NOISE * |travel| (random)
ODO_FLOOR = 2e-5            # minimum wheel std per step (m)
# Systematic errors (wrong wheel radius / axle, slip) grow linearly, not like
# a random walk; extra process noise keeps the covariance honest so that the
# line crossings at nodes are not rejected by the gate.
SYS_ALONG = 0.02 ** 2       # m^2 per m driven  (~2 cm after 1 m)
SYS_HEAD_TURN = 0.06 ** 2   # rad^2 per rad turned (~6 % of every turn)
SYS_HEAD_DRIVE = 0.05 ** 2  # rad^2 per m driven
COMPASS_STD = 0.08          # rad (compass resolution 0.1 -> coarse)
LINE_STD = 0.003            # m, sensor on a line, perpendicular position
CROSS_STD = 0.003           # m, centre of a crossed line
PERSIST = 0.015             # dark for this long (m of sensor travel) =
                            # the sensor is following a line
MAX_CROSS = 0.022           # longer dark runs are not a clean crossing
NODE_ZONE = 0.02            # line-following updates ignored this close to a node
PARALLEL_CLEAR = 0.0075     # crossing runs must be this far from a parallel line
MAX_CROSS_JUMP = 0.04
END_MAX_JUMP = 0.02         # line end must be this close to a node
END_CONFIRM = 0.006         # ... and all sensors white for this long after
END_GATE = 6.25             # 2.5 sigma       # never move the estimate more than this at once
AXIS_TOL = math.radians(25) # run direction must be this close to an axis
GATE = 16.0                 # Mahalanobis gate (4 sigma)
START_STEPS = 15            # supervisor moves the robot on its first step


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def compass_heading(c):
    return math.atan2(c[0], c[1])


# ---------------------------------------------------------------------------
# 3x3 helpers (no numpy needed, so setup.sh stays trivial)
# ---------------------------------------------------------------------------
def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B)))
             for j in range(len(B[0]))] for i in range(len(A))]


def transpose(A):
    return [list(r) for r in zip(*A)]


def mat_add(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


class EKFLocalizer:
    """EKF on (x, y, theta). Feed it raw readings with step()."""

    def __init__(self, wheel_radius=WHEEL_RADIUS, axle=AXLE_LENGTH):
        self.r = wheel_radius
        self.b = axle
        self.s = [0.0, 0.0, 0.0]
        self.P = [[1e-6, 0, 0], [0, 1e-6, 0], [0, 0, 0.01]]
        self.prev_enc = None
        self.last_dth = 0.0
        self.pending_end = None
        # simple baselines for the presentation plots
        self.odo = [0.0, 0.0, 0.0]          # encoders only
        self.odo_c = [0.0, 0.0, 0.0]        # encoders + compass heading
        # per ground sensor: current dark run (list of world points)
        self.runs = [None, None, None]
        self.run_len = [0.0, 0.0, 0.0]
        self.run_centre = [False, False, False]
        self.prev_pts = [None, None, None]
        self.n_line = self.n_cross = self.n_end = self.n_rejected = 0

    # --- public ------------------------------------------------------------
    def reset(self, theta, enc_l, enc_r):
        """Start pose: origin of the frame, heading from the compass."""
        # the robot starts aligned with a line: snap small compass errors
        snapped = round(theta / (math.pi / 2)) * (math.pi / 2)
        if abs(wrap(theta - snapped)) < 0.12:
            theta = snapped
        theta = wrap(theta)
        self.s = [0.0, 0.0, theta]
        self.odo = [0.0, 0.0, theta]
        self.odo_c = [0.0, 0.0, theta]
        self.P = [[1e-6, 0, 0], [0, 1e-6, 0], [0, 0, 0.003]]
        self.prev_enc = (enc_l, enc_r)

    def step(self, enc_l, enc_r, compass_theta, ground):
        """One filter step. ground = 3 raw ground sensor values (or None)."""
        dl = (enc_l - self.prev_enc[0]) * self.r
        dr = (enc_r - self.prev_enc[1]) * self.r
        self.prev_enc = (enc_l, enc_r)
        self.predict(dl, dr)
        self.baselines(dl, dr, compass_theta)
        if compass_theta is not None:
            self.update_compass(compass_theta)
        if ground is not None:
            self.update_ground(ground)

    @property
    def pose(self):
        return tuple(self.s)

    def sigma(self):
        return (math.sqrt(max(0.0, self.P[0][0])),
                math.sqrt(max(0.0, self.P[1][1])),
                math.sqrt(max(0.0, self.P[2][2])))

    # --- prediction -----------------------------------------------------------
    def predict(self, dl, dr):
        x, y, th = self.s
        ds = 0.5 * (dl + dr)
        dth = (dr - dl) / self.b
        m = th + 0.5 * dth
        c, s = math.cos(m), math.sin(m)
        self.s = [x + ds * c, y + ds * s, wrap(th + dth)]
        self.last_dth = dth

        F = [[1, 0, -ds * s], [0, 1, ds * c], [0, 0, 1]]
        k = ds / (2.0 * self.b)
        W = [[0.5 * c + k * s, 0.5 * c - k * s],
             [0.5 * s - k * c, 0.5 * s + k * c],
             [-1.0 / self.b, 1.0 / self.b]]
        ql = (ODO_NOISE * abs(dl) + ODO_FLOOR) ** 2
        qr = (ODO_NOISE * abs(dr) + ODO_FLOOR) ** 2
        WQ = [[W[i][0] * ql, W[i][1] * qr] for i in range(3)]
        self.P = mat_add(mat_mul(mat_mul(F, self.P), transpose(F)),
                         mat_mul(WQ, transpose(W)))
        qa = SYS_ALONG * abs(ds)
        self.P[0][0] += qa * c * c
        self.P[0][1] += qa * c * s
        self.P[1][0] += qa * c * s
        self.P[1][1] += qa * s * s
        self.P[2][2] += SYS_HEAD_TURN * abs(dth) + SYS_HEAD_DRIVE * abs(ds)

    def baselines(self, dl, dr, compass_theta):
        for pose, use_c in ((self.odo, False), (self.odo_c, True)):
            ds = 0.5 * (dl + dr)
            dth = (dr - dl) / self.b
            m = pose[2] + 0.5 * dth
            pose[0] += ds * math.cos(m)
            pose[1] += ds * math.sin(m)
            pose[2] = wrap(pose[2] + dth)
            if use_c and compass_theta is not None:
                pose[2] = wrap(pose[2] + 0.05 * wrap(compass_theta - pose[2]))

    # --- generic scalar update ------------------------------------------------
    def scalar_update(self, innovation, H, R, gate=GATE):
        PH = [sum(self.P[i][k] * H[k] for k in range(3)) for i in range(3)]
        S = sum(H[i] * PH[i] for i in range(3)) + R
        if innovation * innovation / S > gate:
            self.n_rejected += 1
            return False
        K = [PH[i] / S for i in range(3)]
        for i in range(3):
            self.s[i] += K[i] * innovation
        self.s[2] = wrap(self.s[2])
        # Joseph-free form, symmetrised
        self.P = [[self.P[i][j] - K[i] * PH[j] for j in range(3)] for i in range(3)]
        for i in range(3):
            for j in range(i):
                v = 0.5 * (self.P[i][j] + self.P[j][i])
                self.P[i][j] = self.P[j][i] = v
        return True

    def update_compass(self, theta_c):
        self.scalar_update(wrap(theta_c - self.s[2]), [0, 0, 1],
                           COMPASS_STD ** 2, gate=1e9)

    # --- ground sensors -------------------------------------------------------
    def sensor_point(self, k, s=None):
        x, y, th = s or self.s
        a, b = GROUND_POS[k]
        c, sn = math.cos(th), math.sin(th)
        return x + a * c - b * sn, y + a * sn + b * c

    def sensor_H(self, k, axis):
        """d(point coordinate)/d(state) for axis 0 (x) or 1 (y)."""
        th = self.s[2]
        a, b = GROUND_POS[k]
        if axis == 0:
            return [1.0, 0.0, -a * math.sin(th) - b * math.cos(th)]
        return [0.0, 1.0, a * math.cos(th) - b * math.sin(th)]

    @staticmethod
    def run_axis(dx, dy):
        """Axis (0 = x, 1 = y) a displacement is aligned with, or None."""
        ang = math.atan2(abs(dy), abs(dx))
        if ang < AXIS_TOL:
            return 0
        if ang > math.pi / 2 - AXIS_TOL:
            return 1
        return None

    def update_ground(self, values):
        if self.pending_end is not None:
            pt = self.sensor_point(1)
            prev = self.prev_pts[1]
            moved = 0.0 if prev is None else math.hypot(pt[0] - prev[0], pt[1] - prev[1])
            self.confirm_line_end(values, moved)
        for k in range(3):
            pt = self.sensor_point(k)
            prev = self.prev_pts[k]
            self.prev_pts[k] = pt
            moved = 0.0 if prev is None else math.hypot(pt[0] - prev[0], pt[1] - prev[1])
            dark = values[k] < GROUND_DARK
            if values[1] < GROUND_DARK and self.runs[k] is not None:
                self.run_centre[k] = True

            if dark:
                if self.runs[k] is None:
                    self.runs[k] = [pt]
                    self.run_len[k] = 0.0
                    self.run_centre[k] = False
                else:
                    self.runs[k].append(pt)
                    self.run_len[k] += moved
                run = self.runs[k]
                if self.run_len[k] >= PERSIST and moved > 1e-4:
                    # following a line: the line is parallel to the run
                    dx = run[-1][0] - run[-PERSIST_N(run)][0]
                    dy = run[-1][1] - run[-PERSIST_N(run)][1]
                    axis = self.run_axis(dx, dy)
                    # near a node the sensor may be on the crossing line
                    # (corners, T junctions): only use it mid-segment
                    along = abs(pt[axis] - round(pt[axis] / CELL) * CELL) \
                        if axis is not None else 0.0
                    if axis is not None and along > NODE_ZONE:
                        perp = 1 - axis          # coordinate across the line
                        line = round(pt[perp] / CELL) * CELL
                        if self.scalar_update(line - pt[perp],
                                              self.sensor_H(k, perp),
                                              LINE_STD ** 2):
                            self.n_line += 1
            elif self.runs[k] is not None:
                run, length = self.runs[k], self.run_len[k]
                self.runs[k] = None
                if length >= PERSIST:
                    self.line_end(k, run, pt)
                    continue
                # an outer sensor crossing a branch at a node: the centre
                # sensor is on a line too. Without it, the outer sensor just
                # touched the side of the line the robot drifted away from.
                clean = k == 1 or self.run_centre[k]
                if clean and 0.004 < length < MAX_CROSS and len(run) >= 2:
                    # short dark run: the sensor crossed a line; the line is
                    # perpendicular to the run and passes through its middle
                    dx = run[-1][0] - run[0][0]
                    dy = run[-1][1] - run[0][1]
                    axis = self.run_axis(dx, dy)
                    if axis is not None:
                        mid = 0.5 * (run[0][axis] + run[-1][axis])
                        line = round(mid / CELL) * CELL
                        # crossings only happen at nodes: the other
                        # coordinate must be close to a grid line too
                        other = 0.5 * (run[0][1 - axis] + run[-1][1 - axis])
                        off = abs(other - round(other / CELL) * CELL)
                        # ... but not ON a line parallel to the run: then the
                        # sensor just lost and found again the line it follows
                        near_node = PARALLEL_CLEAR < off < 0.03
                        # innovation measured at the run middle; the pose
                        # error barely changes over ~1 cm of travel
                        if near_node and abs(line - mid) < MAX_CROSS_JUMP and \
                                self.scalar_update(line - mid,
                                              self.sensor_H(k, axis),
                                              CROSS_STD ** 2):
                            self.n_cross += 1


    def line_end(self, k, run, pt):
        """A sensor that was following a line goes white: if it left the
        line through its end (corner, dead end), the end is at a node."""
        if abs(self.last_dth) > 0.01:
            return                      # spinning: left the line sideways
        n = PERSIST_N(run)
        dx, dy = run[-1][0] - run[-n][0], run[-1][1] - run[-n][1]
        axis = self.run_axis(dx, dy)
        if axis is None or axis != self.run_axis(run[-1][0] - run[0][0],
                                                 run[-1][1] - run[0][1]):
            return                      # turning: left the line sideways
        perp = 1 - axis
        if abs(pt[perp] - round(pt[perp] / CELL) * CELL) > LINE_HALF:
            return                      # drifted off the side of the line
        sign = 1.0 if (dx, dy)[axis] > 0 else -1.0
        edge = 0.5 * (run[-1][axis] + pt[axis])
        node = round((edge - sign * LINE_HALF) / CELL) * CELL
        innovation = node + sign * LINE_HALF - edge
        if abs(innovation) < END_MAX_JUMP:
            # confirm later: if any sensor sees black again soon, the robot
            # only drifted sideways off the line
            self.pending_end = [k, axis, innovation, 0.0]

    def confirm_line_end(self, values, moved):
        k, axis, innovation, travel = self.pending_end
        if any(v < GROUND_DARK for v in values):
            self.pending_end = None
            return
        travel += moved
        self.pending_end[3] = travel
        if travel >= END_CONFIRM:
            self.pending_end = None
            if self.scalar_update(innovation, self.sensor_H(k, axis),
                                  CROSS_STD ** 2, gate=END_GATE):
                self.n_end += 1


def PERSIST_N(run):
    """How many samples back to look to get the run direction."""
    return min(len(run), 6)


# ---------------------------------------------------------------------------
# Webots wrapper
# ---------------------------------------------------------------------------
class WebotsLocalizer:
    def __init__(self, robot, timestep, debug_gps=DEBUG_GPS, log_file=LOG_FILE):
        self.robot = robot
        self.ts = timestep
        self.enc_l = robot.getDevice("left wheel sensor")
        self.enc_r = robot.getDevice("right wheel sensor")
        self.enc_l.enable(timestep)
        self.enc_r.enable(timestep)
        self.compass = robot.getDevice("compass")
        self.compass.enable(timestep)
        self.ground = []
        for name in ("gs0", "gs1", "gs2"):
            dev = robot.getDevice(name)
            if dev is not None:
                dev.enable(timestep)
                self.ground.append(dev)
        self.ekf = EKFLocalizer()
        self.steps = 0
        self.ready = False
        self.x = self.y = self.th = 0.0

        # ---- DEBUG ONLY: GPS as ground truth --------------------------------
        self.gps = None
        self.log = None
        if debug_gps:
            try:
                self.gps = robot.getDevice("gps")
            except Exception:
                self.gps = None
            if self.gps is None:
                print("[loc] DEBUG_GPS is on but the world has no GPS: "
                      "add 'GPS { }' to the e-puck turretSlot")
            else:
                self.gps.enable(timestep)
                self.log = open(log_file, "w")
                self.log.write("t,x,y,th,sx,sy,sth,gx,gy,gth,err,"
                               "odo_x,odo_y,odo_err,odoc_x,odoc_y,odoc_err\n")
        self.gps0 = None
        self.errors = []
        self.calib = {"gps_dist": 0.0, "enc_dist": 0.0,
                      "turn_true": 0.0, "turn_enc": 0.0}
        self.prev_true = None

    # -- sensors ---------------------------------------------------------------
    def read_compass(self):
        c = self.compass.getValues()
        if c is None or any(v != v for v in c):
            return None
        th = compass_heading(c)
        if EXTRA_NOISE > 0:
            th = wrap(th + random.gauss(0.0, EXTRA_NOISE))
        return th

    def read_encoders(self):
        l, r = self.enc_l.getValue(), self.enc_r.getValue()
        if EXTRA_NOISE > 0 and self.ekf.prev_enc is not None:
            pl, pr = self.ekf.prev_enc
            l = pl + (l - pl) * (1.0 + random.gauss(0.0, EXTRA_NOISE))
            r = pr + (r - pr) * (1.0 + random.gauss(0.0, EXTRA_NOISE))
        return l, r

    def update(self):
        """Call once per robot.step(). Returns False while starting up."""
        self.steps += 1
        if not self.ready:
            if self.steps < START_STEPS:
                return False
            th = self.read_compass()
            if th is None:
                return False
            l, r = self.enc_l.getValue(), self.enc_r.getValue()
            self.ekf.reset(th, l, r)
            self.ready = True
            self.set_pose()
            if self.gps is not None:
                self.gps0 = self.gps_centre(th)
            print("[loc] started, heading %.1f deg" % math.degrees(self.th))
            return True

        l, r = self.read_encoders()
        ground = [g.getValue() for g in self.ground] if len(self.ground) == 3 else None
        th_c = self.read_compass()
        self.ekf.step(l, r, th_c, ground)
        self.set_pose()
        if self.gps is not None:
            self.debug_log(th_c)
        return True

    def set_pose(self):
        self.x, self.y, self.th = self.ekf.s

    def snap_to_line(self, k, perp, line):
        """FIX: ground sensor k is known to be on the line whose coordinate
        `perp` (0 = x, 1 = y) is `line` (the robot lost the line and found it
        again by searching). Move the estimate across the line so the sensor
        sits on it. The normal update cannot do this when the error is already
        larger than its gate."""
        e = self.ekf
        pt = e.sensor_point(k)
        shift = line - pt[perp]
        e.s[perp] += shift
        for i in range(3):
            if i != perp:
                e.P[perp][i] = e.P[i][perp] = 0.0
        e.P[perp][perp] = 0.004 ** 2
        e.prev_pts = [None, None, None]
        e.runs = [None, None, None]
        e.pending_end = None
        self.set_pose()
        return shift

    # -- DEBUG ONLY ------------------------------------------------------------
    def gps_centre(self, th):
        g = self.gps.getValues()
        return (g[0] + GPS_OFFSET * math.cos(th), g[1] + GPS_OFFSET * math.sin(th))

    def debug_log(self, th_c):
        if th_c is None:
            return
        gx, gy = self.gps_centre(th_c)
        tx, ty = gx - self.gps0[0], gy - self.gps0[1]
        err = math.hypot(self.x - tx, self.y - ty)
        self.errors.append(err)
        o, oc = self.ekf.odo, self.ekf.odo_c
        sx, sy, sth = self.ekf.sigma()
        t = self.robot.getTime()
        self.log.write("%.3f,%.5f,%.5f,%.4f,%.5f,%.5f,%.4f,%.5f,%.5f,%.4f,%.5f,"
                       "%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n" % (
                           t, self.x, self.y, self.th, sx, sy, sth, tx, ty, th_c, err,
                           o[0], o[1], math.hypot(o[0] - tx, o[1] - ty),
                           oc[0], oc[1], math.hypot(oc[0] - tx, oc[1] - ty)))
        # calibration data: true vs encoder distance / rotation
        l, r = self.ekf.prev_enc
        if self.prev_true is not None:
            pl, pr, px, py, pth = self.prev_true
            dl, dr = (l - pl) * self.ekf.r, (r - pr) * self.ekf.r
            d_gps = math.hypot(tx - px, ty - py)
            d_enc = 0.5 * (dl + dr)
            if abs(dr - dl) < 1e-4 and d_enc > 1e-4:     # driving straight
                self.calib["gps_dist"] += d_gps
                self.calib["enc_dist"] += d_enc
            elif abs(d_enc) < 2e-4 and abs(dr - dl) > 1e-3:   # spinning
                self.calib["turn_true"] += abs(wrap(th_c - pth))
                self.calib["turn_enc"] += abs(dr - dl) / self.ekf.b
        self.prev_true = (l, r, tx, ty, th_c)
        if int(t * 1000) % 5000 < self.ts:
            print("[loc] t=%.0f est=(%.3f, %.3f) gps=(%.3f, %.3f) err=%.1f mm "
                  "(odometry only %.1f mm)" % (
                      t, self.x, self.y, tx, ty, err * 1000,
                      1000 * math.hypot(o[0] - tx, o[1] - ty)))

    def close(self):
        e = self.ekf
        print("[loc] updates: %d line, %d crossing, %d line end, %d rejected"
              % (e.n_line, e.n_cross, e.n_end, e.n_rejected))
        if self.log is None:
            return
        self.log.close()
        if self.errors:
            errs = sorted(self.errors)
            print("[loc] position error: mean %.1f mm, median %.1f mm, "
                  "max %.1f mm, final %.1f mm" % (
                      1000 * sum(errs) / len(errs), 1000 * errs[len(errs) // 2],
                      1000 * errs[-1], 1000 * self.errors[-1]))
        c = self.calib
        if c["enc_dist"] > 0.3:
            print("[loc] calibration: WHEEL_RADIUS ~ %.5f" %
                  (e.r * c["gps_dist"] / c["enc_dist"]))
        if c["turn_enc"] > 3.0 and c["turn_true"] > 1.0:
            print("[loc] calibration: AXLE_LENGTH ~ %.4f (compass-based, coarse)" %
                  (e.b * c["turn_enc"] / c["turn_true"]))
        print("[loc] log written to", LOG_FILE)
