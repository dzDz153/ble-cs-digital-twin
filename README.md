# ble-cs-digital-twin

Bluetooth 6.0 Channel Sounding (CS) measurements recorded in motion, with motion-capture ground truth, and a digital twin of the same corridor as a `.dmodl` model. Python scripts run the model with the [modelSolver](https://github.com/idzafic/modelSolver) core, which is available in Python through the [dTwin](https://github.com/idzafic/dTwin) package.

The repository accompanies the paper *Digital Twin Identification for Bluetooth 6.0 Channel Sounding Ranging* by Dzenita Dzafic, Izudin Džafić, and Michael Sedlak (in preparation).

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
| `data/channel_sounding/` | the 37,848 CS procedures of the paper, from 10 runs of 10 min: raw tones, distances and true distance ([description](data/README.md)) |
| `data/motion/`, `data/map/` | full tag tracks at 20 Hz, reflector survey and corridor plan ([description](data/README.md)) |
| `model/corridor/` | twin of the surveyed corridor with 40 paths and the fitted values, the model of Listing 1 in the paper |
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

## About the corridor model

- The `.dmodl` describes the propagation paths, the tag motion and the radio front end. In the paper, a random echo tail and receiver noise are added on top. Without these two, simulated distances come closer to the true distance than recorded ones, so the ranging results of the paper need the full generator.
- The values are fitted to this corridor and this hardware, and they work together as a set. `model/corridor/params_fitted.json` lists an interval and a class for each value; many single values have wide intervals. Script names in its `source` fields refer to the identification code, which is not in this repository.
- The final fit uses all ten runs. For an independent test of the model, use recordings from outside this dataset.

## Citation and license

Please cite the paper above ([CITATION.cff](CITATION.cff)). If you use dTwin or modelSolver, also cite the [papers listed by dTwin](https://github.com/idzafic/dTwin#22-how-to-cite-dtwin).

Code and models: [MIT](LICENSE). Data in `data/`: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). dTwin is a separate package with its own license.
