# Minimax Regulation Limits with Control-Dependent Sensing

Stanislav Kim and Anton Pyrkin

How accurately can a cart-pole be balanced if reducing the force also weakens the position measurements? This repository contains the two controllers, the linear and MuJoCo simulations, and the data for all 3,042 runs.

![State norm and command over the full response and the last two blocks](figures/cartpole_traces.png)

The shaded intervals mark the four measurements at the start of each block. With passive sensing, the controller can measure both positions at zero force. Lines show the linear model and symbols show MuJoCo samples.

[Noise dependence](figures/cartpole_noise_rate.pdf) · [Time histories](figures/cartpole_traces.pdf) · [Controller comparison](figures/cartpole_floor_comparison.pdf)

## Reproduce the results

From the repository root on Linux with Python 3.10, run

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py saved --output output/saved
```

Open `output/saved/figures/` for the three PDFs. The same run writes the controller tables, bounds and sensitivity results.

To select both controllers again and run every simulation, use a fresh directory.

```sh
python reproduce.py full --output output/full
```

The full run reports the largest change in peak state norm across 97 groups of trials.

## Compare the controllers

On the nominal linear plant, the cyclic controller’s worst-case radius exceeds 18.2 times the observer’s throughout the common admissible noise range. To verify the bound with Python and NumPy alone, run

```sh
python verify_comparison.py
```

[Experiment design](Numerical_details.md) · [Recorded trajectories](experiments/sensing_mujoco/results) · [Reference tables](reference_tables) · [Interval bounds](reference_tables/intervals.json)
