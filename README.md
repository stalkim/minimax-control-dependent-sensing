# Minimax Regulation Limits with Control-Dependent Sensing

Stanislav Kim and Anton Pyrkin, ITMO University

[![DOI](https://zenodo.org/badge/github/1496771867.svg)](https://doi.org/10.5281/zenodo.25209502)

How accurately can a cart balance a pole if reducing the force also weakens the position measurements? We compare cyclic sensing and steering with an observer that keeps the sensing gain above a prescribed minimum.

![Cart-pole state norm and command at startup and during one later block](figures/cartpole_traces.png)

The left panels compare the linear model with MuJoCo at startup. The right panels show two MuJoCo runs with different sensors. Each block begins with four measurements. The passive gain lets the controller take them at zero force.

[Heated element and voltage bands](schematic/sensing_intervals.pdf) · [Cost of probing](figures/cartpole_noise_rate.pdf) · [State and input trajectories](figures/cartpole_traces.pdf) · [Simulation results and design tables](Cartpole_results.pdf)

## Reproduce the results

The repository includes all [3,042 recorded trajectories](experiments/sensing_mujoco/results), the [experiment design](Numerical_details.md) and the [reference tables](reference_tables). From the repository root on Linux with Python 3.10, run

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py saved --output output/saved
```

Open `output/saved/figures/` for the four numerical plots. The same command generates the design tables, bounds and sensitivity results. Figure 1 shows a heated element and the voltage readings possible at two resistances. The bands overlap up to and including the marked point. To rebuild it, run `pdflatex sensing_intervals.tex` in [schematic](schematic). To typeset the tables and supplementary plots, run `pdflatex Cartpole_results.tex` in the repository root. Both PDFs are included.

To repeat the controller selection and all simulations, run `python reproduce.py full --output output/full`. Use a new directory for each run. The program compares peak state norms across 97 groups of trials.

## Compare the controllers

On the nominal linear plant, the observer has a smaller worst-case radius than every admissible cyclic policy in the fixed-horizon family studied in the paper. The best steering horizon in that family is 22 steps. The simulation study uses 32. See the [steering horizon comparison](figures/cartpole_horizons.pdf) and the [finite trials](figures/cartpole_trials.pdf).

The following checks use the stored model matrices and outward-rounded interval arithmetic. Each comparison should produce no differences.

```sh
python verify_comparison.py > comparison.json
diff -u reference_tables/intervals.json comparison.json
python verify_horizons.py > horizons.json
diff -u reference_tables/horizons.json horizons.json
```
