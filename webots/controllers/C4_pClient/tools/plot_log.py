"""Plot localization_log.csv (written when DEBUG_GPS = True in localization.py).

    python3 tools/plot_log.py path/to/localization_log.csv  [out_prefix]

Makes <out_prefix>_error.png (error vs time: EKF vs odometry baselines) and
<out_prefix>_path.png (estimated path vs GPS path). Needs matplotlib.
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "localization_log.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "localization"
rows = list(csv.DictReader(open(path)))
col = {k: [float(r[k]) for r in rows] for k in rows[0]}
mm = lambda v: [1000 * x for x in v]  # noqa: E731

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(col["t"], mm(col["odo_err"]), label="encoders only", color="#c44e52")
ax.plot(col["t"], mm(col["odoc_err"]), label="encoders + compass", color="#dd8452")
ax.plot(col["t"], mm(col["err"]), label="EKF (encoders + compass + ground)", color="#4c72b0", lw=2)
ax.set_xlabel("time (s)")
ax.set_ylabel("position error vs GPS (mm)")
ax.set_yscale("log")
ax.grid(alpha=.3)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)
fig.tight_layout()
fig.savefig(out + "_error.png", dpi=150)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(col["gx"], col["gy"], color="#999999", lw=3, label="GPS (ground truth)")
ax.plot(col["odo_x"], col["odo_y"], color="#c44e52", lw=1, label="encoders only")
ax.plot(col["x"], col["y"], color="#4c72b0", lw=1.2, label="EKF estimate")
ax.set_aspect("equal")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.grid(alpha=.3)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(out + "_path.png", dpi=150)

e = sorted(col["err"])
print("samples %d  mean %.1f mm  median %.1f mm  max %.1f mm  final %.1f mm" % (
    len(e), 1000 * sum(e) / len(e), 1000 * e[len(e) // 2], 1000 * e[-1], 1000 * col["err"][-1]))
print("saved", out + "_error.png", out + "_path.png")
