# Data

One initiator (tag) was carried through a corridor while a reflector stood still at one of five spots, A to E. Each spot was recorded for 10 min on 17 and 18 December 2026.

## channel_sounding/

`cs-mocap.parquet` has one row per CS procedure. See its [README](channel_sounding/README.md) for all columns. Read one run with `cs_twin.data.load_cs("261217-1reflC")`.

The paper uses 37,848 procedures. The file holds all 38,906 recorded ones, including 1,058 without a known tag position or with too few usable tones. `paper_selection` returns the procedures of the paper: the tag position is known, and at least one antenna path has 20 or more tones of high quality on both devices.

```python
from cs_twin.data import load_cs, paper_selection
d = paper_selection(load_cs())      # 37,848 rows
```

| Reflector spot | A | B | C | D | E | All |
|---|---|---|---|---|---|---|
| 17 December | 3,551 | 3,753 | 4,174 | 3,771 | 3,697 | 18,946 |
| 18 December | 3,479 | 4,060 | 4,013 | 3,709 | 3,641 | 18,902 |
| Both days | 7,030 | 7,813 | 8,187 | 7,480 | 7,338 | 37,848 |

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
