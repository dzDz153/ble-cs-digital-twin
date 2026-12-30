# Data

One initiator (tag) was carried through a corridor while a reflector stood still at one of five spots, A to E. Each spot was recorded for 10 min on 17 and 18 December 2026.

## channel_sounding/

`cs-mocap.parquet` has one row per CS procedure. See its [README](channel_sounding/README.md) for all columns. Read one run with `cs_twin.data.load_cs("261217-1reflC")`.

## motion/

- `<day>_<spot>.csv`: tag marker at 20 Hz in the camera (Qualisys) frame of that day, also between CS procedures.
  - `t_s`: seconds from the start of the capture
  - `x_mm`, `y_mm`, `z_mm`: position
  - `frame`: camera frame at 340 Hz
  - `traj`: Qualisys trajectory ID
- `runs.csv`: reflector position, time window, number of rows and tag visibility of each run.

Frames without a visible tag are missing. A few isolated stray points remain. The capture of 17 December, spot A, is called `261217-4reflA` in `runs.csv` and `261217-1reflA` in the CS table.

## map/

- `reflectors_2026-12-18.csv`: surveyed reflector spots in the testbed frame (m).
- `corridor-plan.svg`: walls in metres. SVG x is testbed y (along the corridor), SVG y is testbed x (across).

`cs_twin.data` fits a rotation and shift between the camera frame and the testbed frame for each day, using the five reflector spots.
