# LunaRover-AI

Simulation of an autonomous lunar rover: synthetic terrain, obstacle detection, mapping, path planning and an energy model, with mission dashboard plots.

## Contents
Layout: `src/` modules, `scripts/run_rover_simulation.py`, `tests/`, `results/`.
`terrain_generator.py`; `obstacle_detection.py`; `mapping.py`; `path_planner.py`; `rover_model.py`; `energy_model.py`; `run_rover_simulation.py`, `main.py`; `visualization.py`; tests for terrain, mapping, path planner, rover and energy model; figures for terrain, planned path and energy profile.

## Run
```
pip install -r requirements.txt
python main.py
python -m pytest
```
99 tests pass.

## Limits
Generated terrain and a simplified rover model. Not validated against lunar data or flight hardware.

Licence: MIT.
