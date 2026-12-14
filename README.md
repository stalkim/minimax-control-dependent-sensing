# Minimax Regulation Limits with Control-Dependent Sensing

**Stanislav Kim and Anton Pyrkin**

What happens when reducing a control input also makes a sensor less informative? The cart-pole example compares a controller that alternates observation and steering with an observer that keeps the input magnitude above a prescribed minimum.

This repository contains the Python code, design calculations and 3,042 recorded trajectories for the paper. You can [check the nominal comparison](#verified-nominal-comparison) without running MuJoCo, reproduce the figures from saved records, or repeat both simulation campaigns.

![Cart-pole state norm and command over the full response and the final two blocks, with and without passive sensing](figures/cartpole_traces.png)

The shaded intervals mark observation steps. Lines show the linear model and markers show selected MuJoCo samples. With passive sensing the controller can measure both positions at zero force.

[Figure 1 · Noise dependence](figures/cartpole_noise_rate.pdf) · [Figure 2 · Time histories](figures/cartpole_traces.pdf) · [Figure 3 · Controller comparison](figures/cartpole_floor_comparison.pdf) · [Numerical details](Numerical_details.md)

## Reproduction

The reference runs used Linux x86-64, CPython 3.10.12, MuJoCo 3.3.7, dm-control 1.0.34, NumPy 1.26.4 and SciPy 1.11.4. The upstream [DeepMind Control Suite cart-pole](https://github.com/google-deepmind/dm_control/tree/1.0.34/dm_control/suite) is supplied by the pinned Python package. See the [model source and attribution](experiments/sensing_mujoco/SOURCE.md).

```sh
git clone https://github.com/stalkim/minimax-control-dependent-sensing.git
cd minimax-control-dependent-sensing
sha256sum --check --quiet SHA256SUMS
python3.10 -m venv .venv
.venv/bin/python -m pip install -r environment.lock.txt
```

Rebuild Figures 1–3, the tables of designs and coefficients, the six-block periodic comparison and the switching sensitivity comparison, and audit all saved records. This uses the bundled trajectories. The sensitivity comparison alone regenerates 18 paired linear cases.

```sh
.venv/bin/python reproduce.py saved --output review-saved
```

Start again from the published mechanics, select both designs and run both complete campaigns and the same audits and analyses. Each invocation needs a fresh output directory. The two campaign drivers allow 600 seconds each for trajectories. In the reference environment they each took about 1–2 minutes. Auditing, reading compressed arrays, figure generation and disk I/O take additional time. No display is needed. The wheel includes the upstream simulator model. `MUJOCO_GL=disable` and one BLAS thread are set by the launcher.

```sh
.venv/bin/python reproduce.py full --output review-full
```

`review-{saved,full}/figures/` contains the three vector PDFs. `review_numeric.json` contains the revised lower curves, paired-policy coefficients, phase-nine repetition, rank tests and selected effort metrics. `design_tables/` contains CSV candidate and convergence tables and full-precision matrices. `sensitivity.json` contains an entry for each paired trial at the smallest common noise level. The two `*_audit.json` files contain tolerances, maxima, record counts, replay and diagnostic notes. `review-full/run_comparison.json` compares each output array to the released trajectories by scenario ID and group, including command sign and group-peak differences. The archived and rerun result directories are always distinct.

## Verified nominal comparison

Run independently of the simulations with the same Python environment.

```sh
.venv/bin/python verify_comparison.py > check.json
diff -u comparison_certificate.json check.json
```

The interval check uses `reference_tables/selected_model.json` and the selected multipliers and noise cap in `review_numeric_reference.json`. The latter file's nominal state and input checks at the common cap concern the interval shared with the cyclic law. At the observer's own nominal cap the corresponding bounds are 0.21732 and 0.70813 (rounded up).

## Reading the plots

See [Numerical_details.md](Numerical_details.md) for the settings, design tables, additional digits, source files and sample windows. Figure 1 uses the noise level relative to the zero-probe threshold. Panel (a) shows linear bounds and peaks, and (b) shows 100 |P_M − P_L| / P_L, with both peaks taken over the same group of 54 cases. In Figure 2 each command is held for 50 ms. Shading indicates the first four commands of every block and selected MuJoCo samples are shown with open symbols. Figure 3(a) compares the nominal policies in units of √ε on the common range. Figure 3(b) shows unscaled linear observer peaks and the bounds for the combined uncertainty class.

## Scope of the interval calculation

Each entry of A, b, Cbar, K_f and L_f is the exact rational value of the binary64 number obtained by reading its JSON representation. The initial ball includes both the decimal 0.034 and that radius rounded to binary64. Each operation on interval endpoints uses Python integers on a grid of spacing 10⁻¹⁸⁰. Array products use NumPy object arrays. The implementation checks the two Gram inverses, an unstable real eigenvalue, the contracting power and the full tail of the observer convolution. The command bounds apply at the upper end of the noise interval and decrease with decreasing noise. Lower endpoints of the command intervals in the output describe the bound formula at the upper end only.

For the specified nominal mathematical policies and 0 < ε ≤ 3.494·10⁻⁹ the lower bound on the ratio exceeds 273/15 = 18.2. The decimal estimate 18.35 is for the expression evaluated at the selected tunings. These statements do not certify a finite-precision closed-loop implementation or nonlinear mechanics.

## Data layout and protocol

All archived campaigns are in `experiments/sensing_mujoco/results/`. The versioned `run_vector_v2_20260923` campaign contains 1,944 trajectories over 432 commands each. `run_floor_v1_20260923` contains 1,098 trajectories over 720 commands each. In each directory, `cases.csv` keys one trajectory per `case_id`, `summary.csv` groups the same cases, and `trajectories/<case_id>.npz` stores normalized states, actual commands, observations, per-step errors and diagnostics. The second campaign adds disturbance vectors, native-step and command-application records. File hashes are in `SHA256SUMS`. The first run's final window covers states 360 through 432 inclusive and commands 360 through 431. The second window covers states 648 through 720 and commands 648 through 719. The 73 states bracket 72 transitions.

The simulator is constructed from `get_model_and_assets(num_poles=1)` and `cartpole.Physics.from_xml_string`. Direct physics stepping permits the prescribed horizon without a suite episode reset. Each scalar command is held for five native RK4 steps of 0.01 s. The state logger reads `qpos` and `qvel`. Only the noisy two-channel output reaches either controller. The drivers reject unclipped out-of-range commands. They record native endpoint positions, upright-angle excursions and constraint activity; the observer campaign also stores the cumulative MuJoCo warning counter. The model is loaded from dm-control, not copied into this archive. SHA-256 of the loaded XML is `b1d184ffa2f74260a6ad3113cbf6f539a048055fcf735b7ca2dbe426dd66fc22`. The Python source, asset hashes, physical parameters and versions appear in each `manifest.json` under `source`. The upstream release supplies its own terms. [DeepMind cart-pole, version 1.0.34](https://github.com/google-deepmind/dm_control/tree/1.0.34/dm_control/suite) · [upstream license](https://github.com/google-deepmind/dm_control/blob/1.0.34/LICENSE).

The cyclic campaign starts from the origin or each signed coordinate direction of the declared radius. The observer campaign uses the origin or the signed pole-angle direction. The six errors are zero, constant along either channel, alternating as (−1)^t along either channel and a periodic two-block history. Constant and alternating errors have norm ε at every sample, including steering. Only the periodic history has zero steering errors. Each recorded periodic vector, amplitude, phase and ε is in `manifest.json` under `bounds` (cyclic) or `witnesses` and `certificates` (observer). In the extended range the same cyclic phase-map construction at the extended ε supplies a finite error history for the observer. The cyclic controller is simulated only in the common admissible range. The hand-specified alternating sign pair in `review_numeric.py` is an additional analytical comparison and has a separate six-block replay.

For each candidate probe phase the witness search initializes the unit direction at each signed coordinate axis, the normalized all-ones vector and normalized forced direction when nonzero. Given a direction, each two-channel error sample points along the corresponding transpose-map direction, scaled inward by 1−8 times the binary64 machine epsilon. A zero direction receives zero error. The state for that history sets the next unit direction. The search stops at zero radius, direction change at most 10⁻¹⁰ or 40 iterations. It retains the largest computed value across starts and phases, keeping the earliest tie. The phase ordering and actual vectors are preserved. No additional independent experiments are counted for repeated trajectories or for the sensitivity checks.

`reference_tables/selected_model.json` gives A, b, C̄, D, K, L and closed-loop poles as real/imaginary pairs. In the feedback DARE, Q=I and R is the candidate input weight, with K=−(R+bᵀPb)⁻¹bᵀPA. The dual DARE uses Aᵀ, C̄ᵀ, Q=I and observer weight times I, with L=AS C̄ᵀ(Rₒ+C̄ S C̄ᵀ)⁻¹. `finite_differences.csv` contains the four physical central-difference steps and all adjacent relative changes for each sampling interval. `cyclic_candidates.csv` covers all 16 combinations. Rejections comprise initial-input failure or inverse residual above 10⁻⁷. The highest sufficient ε wins, then the shorter block. `observer_candidates.csv` covers all nine pairs and their reserves. The largest ε wins, then smaller radius coefficient. The original JSON design searches include all available coefficients for each candidate. The selected-model export takes its mechanics metadata from the actual cyclic simulation manifest. The historical vector admission JSON records the final candidate interval (0.2 s) in its global source record; its selected row, actual run and exported selected model use 0.05 s. Input reserve at cap is 1 minus the largest governing analytical command bound. The threshold for nominal designs halves the admitted square root of ε. The four extended regimes share one floor design based on the combined envelope. In the residual generator the normalized nominal predicted state gives the direction. The positive pole-angle coordinate is used at zero.

`reference_tables/numerical_environment.json` records NumPy/SciPy BLAS and LAPACK builds. `review_numeric.py` evaluates the delay-strengthened all-policy bound with λ². The frozen September manifests, summaries, audits, protocol and historical plotting modules preserve the earlier λ calculation. Use the root-level review scripts and `review_numeric.json` to reproduce the figures in the paper. The simulations, admissibility limits and gains used to generate the archived trajectories do not depend on the strengthened lower coefficient.

## Numerical checks and interpretation

The reference values are in `reference_tables/`, `review_numeric_reference.json` and `sensitivity_reference.json`. The all-policy lower coefficient is about 0.5418, the observer upper coefficient about 14.8864, the fixed periodic cyclic witness about 273.1503 and the cyclic upper coefficient about 287.6309. `review_numeric.py` checks the three odd-block phase-nine peaks through six blocks using absolute tolerance 10⁻¹⁴ plus relative tolerance 2·10⁻⁹. The ratio estimate 18.35 concerns an exact lower-bound expression evaluated in floating point. The design and simulation scripts use ordinary binary64 arithmetic. The independent interval verification above uses integer endpoints.

The original record audits use the tolerances reported in their JSON output. They replay the commands from past observations, recompute state/time-window metrics, inspect the linear bounds and confirm the scenario pairing. The cyclic audit retains ten first-odd-block samples outside its requested witness-matching tolerance (absolute 10⁻¹² plus relative 10⁻⁸, maximum difference 2.311·10⁻¹²). Later odd blocks meet that tolerance. The observer campaign's `metadata_notes.json` identifies legacy reference metadata. Its actual horizon is 720 steps and δ=0.

For the smallest matched ε, `sensitivity.py` compares h=3·10⁻⁵ with h=10⁻⁴ after recomputing the two fixed surrogates, observer gains and floor amplitudes. Both runs use precisely the same 18 initial-state/error combinations from the archive. Its comparison reports the two group tail peaks and counts changed command signs at fixed time indices. In the reference run the peaks are 1.67776274459·10⁻⁶ and 1.79803678984·10⁻⁶. The direction change at the input-floor switch makes exact trajectory matching across different arithmetic or perturbed designs an unsuitable convergence criterion. Compare group metrics, admissibility and replay consistency and report sign differences explicitly. The paired perturbation sensitivity is distinct from full reruns using the same design and same environment.
