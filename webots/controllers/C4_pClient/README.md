# C4 agent (Python)

| File | What it does |
|---|---|
| `C4_pClient.py` | Controller: our C3 explorer (mapping, targets, planning, driving), now reading the pose from `localization.py` instead of GPS |
| `localization.py` | Localization **without GPS**: an EKF on (x, y, θ) |
| `setup.sh` | Required by the assignment. Plain Python, nothing to build |
| `tools/sim_localization.py` | Offline test with no Webots: random mazes, noisy wheels/compass, closed loop |
| `tools/plot_log.py` | Makes plots from `localization_log.csv` (Webots run with `DEBUG_GPS = True`) |
| `results/` | Offline test results (plot + table for the slides) |

## Localization (task 1)

* **Prediction:** wheel encoders give the odometry, and the covariance grows with the distance driven and the angle turned.
* **Compass update:** the compass gives an absolute heading. Its resolution is 0.1, so it is coarse (σ = 0.08 rad).
* **Ground-sensor updates:** the black lines lie on a 0.15 m grid. When a ground sensor sees black, its floor point is on a line x = i·0.15 or y = j·0.15.
  * **Following a line:** the sensor stays dark for at least 15 mm, so it fixes the position across the line.
  * **Crossing a line at a node:** a short dark run fixes the position along the line.
  * **Line end (corner or dead end):** the sensor goes white near a node and stays white, so the node position along the line is known.
  * Every update goes through a Mahalanobis gate and plausibility checks, so a sensor that drifts off the line does not pull the estimate.
* **Frame:** the start node is (0, 0) and the axes follow the compass, so maze nodes are on multiples of 0.15 m, the same as in C3.

## Driving and mapping (task 2)

* The ground sensors keep the robot on the line between nodes. It stops and turns on the spot at every corner.
* If all ground sensors go white in the middle of a segment, the robot stops, sweeps for the line and corrects its position.
* The camera only votes for lines and targets while the robot is on a line and not turning fast.
* If no unseen segment is left but targets are missing, the rejected segments are checked again.

## Planning and output files (task 3)

* `planning.path`: shortest closed path through all targets found, one `x y` per line, starting and ending at `0 0`.
* `mapping.map`: the map, 21 lines of 49 characters, start in the centre, with the target numbers.

Both are written to this folder, every 2 s while mapping and again at the end, so a run that is cut short still leaves a result. After mapping, the robot returns to the start. It then drives the planned path only if there is enough time left.

## Webots result

`C3-lab.xml` (7 targets), `rmi_challenge_4.wbt`, no GPS: mapping score 790 of 800, planning score 1.0 (52 cells), back at the start after 277 s of the 450 s.

Known limit: target 6 is white like the floor, so the camera cannot see it.

## GPS only while developing

In `localization.py`, set `DEBUG_GPS = True` and use a world that has `GPS { }` in the e-puck `turretSlot` (`rmi_challenge_4_gps.wbt`). The agent then:

* writes `localization_log.csv`, comparing the estimate with GPS and with the two baselines;
* prints the error every 5 s and a summary at the end, including suggested values for `WHEEL_RADIUS` and `AXLE_LENGTH`.

The estimate never reads GPS. **For the final agent, keep `DEBUG_GPS = False`.** To remove GPS completely, delete the blocks marked `DEBUG ONLY`.

`EXTRA_NOISE = 0.03` adds 3 % noise to the encoders and the compass, to test robustness.

## Offline results (`results/offline_sim_summary.txt`)

These are 10 random mazes, each a full tour of about 7 minutes, with 1 % wheel-radius error, 2 % axle error, 3 % motor noise, 2 % slip and the compass quantised to 0.1:

| Method | Error |
|---|---|
| Encoders only | 14 to 900 mm final error |
| Encoders + compass | 6 to 21 mm final error |
| **EKF (encoders + compass + ground sensors)** | **mean ≈ 2.3 mm, worst ≈ 16 mm** |

The robot stayed on the lines in every run. These numbers come from the offline simulator, not from Webots.
