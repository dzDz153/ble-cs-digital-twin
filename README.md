# ble-cs-digital-twin

Bluetooth 6.0 Channel Sounding (CS) measurements recorded in motion, with motion-capture ground truth, and a digital twin of the same corridor as a `.dmodl` model. Python scripts run the model with the [modelSolver](https://github.com/idzafic/modelSolver) core, which is available in Python through the [dTwin](https://github.com/idzafic/dTwin) package.

The repository accompanies the paper *Identifying Digital Twins from Bluetooth 6.0 Channel Sounding* by Dzenita Dzafic, Izudin Džafić, and Michael Sedlak (in preparation).

![Motion tracks](figures/motion_tracks.png)

*Tag tracks of all ten runs on the corridor plan. The star is the reflector.*

## Quick start

```bash
pip install -r requirements.txt
python scripts/simulate_procedure.py                          # one simulated procedure in each model
python scripts/replay_recordings.py --run 261217-1reflC       # recorded procedures through the twin, 1 to 2 min
python scripts/plot_motion.py                                 # the figure above
python -m pytest                                              # checks, about 1 min
```

No separate modelSolver binary is needed.

## Content

| Folder | Content |
|---|---|
| `data/channel_sounding/` | 38,906 CS procedures in 10 runs of 10 min: raw tones, distances and true distance ([description](data/channel_sounding/README.md)) |
| `data/motion/`, `data/map/` | full tag tracks at 20 Hz, reflector survey and corridor plan ([description](data/README.md)) |
| `model/corridor/` | twin of the surveyed corridor with 40 paths and the fitted values |
| `model/room/` | general box-shaped room with 12 paths and generic values, a starting point for other places |
| `cs_twin/` | Python package: solver interface, data loading, NumPy reference |
| `scripts/`, `tests/` | examples and checks |

## Use the twin in Python

```python
import numpy as np
from cs_twin import CorridorTwin, ifft_distance

rng = np.random.default_rng(1)
twin = CorridorTwin(ax=1.09, ay=14.53, az=1.40, zt=1.2)   # reflector position and tag height
twin.set_antenna_path(0)                                  # fitted hardware values, path 0 to 3
twin.draw_paths(rng)                                      # random path amplitudes and phases
twin.reset(px=1.3, py=19.0, vy=1.0)                       # tag position and velocity
result = twin.procedure(rng=rng)                          # 72 tones while the tag moves
print(result["distance"], ifft_distance(result["H"]))
```

In the corridor model, x runs across and y along the corridor, and z is the height above the floor. Positions in the recordings are in the camera frame. `cs_twin.data.poses` converts them.

`twin.step()` advances the solver by one step, and `twin.set_params()` changes parameters between steps. For another room, use `RoomTwin` and set its size, anchor position and reflection coefficients.

Each `.dmodl` is written by the Python script next to it (`build_dmodl_fitted.py`, `build_dmodl.py`), because the language has no loops. Change the script, not the `.dmodl`.

## What the model covers

- The `.dmodl` holds the distinct propagation paths, the tag motion and the front end. The random echo tail and the receiver noise used in the paper are **not** part of it. Simulated distances are therefore clearly more accurate than recorded ones, and the scripts here do not reproduce the ranging results of the paper.
- The fitted values describe this corridor and hardware as a set. Many are weakly determined one by one. `model/corridor/params_fitted.json` gives an interval and a class for each. Script names in its `source` fields refer to the identification code, which is not included.
- All ten runs were used for the final fit, so they are not independent test data for this model.

## Citation and license

Please cite the paper above ([CITATION.cff](CITATION.cff)). If you use dTwin or modelSolver, also cite the [papers listed by dTwin](https://github.com/idzafic/dTwin#22-how-to-cite-dtwin).

Code and models: [MIT](LICENSE). Data in `data/`: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). dTwin is a separate package with its own license.
