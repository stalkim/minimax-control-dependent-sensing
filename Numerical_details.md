# Cart-pole experiment

## Model and measurements

We used the single-pole balance task from [DeepMind Control Suite 1.0.34](https://github.com/google-deepmind/dm_control/tree/1.0.34/dm_control/suite) with MuJoCo 3.3.7. The installed package supplies the [model](https://github.com/google-deepmind/dm_control/blob/1.0.34/dm_control/suite/cartpole.xml) and [task](https://github.com/google-deepmind/dm_control/blob/1.0.34/dm_control/suite/cartpole.py) under the [upstream license](https://github.com/google-deepmind/dm_control/blob/1.0.34/LICENSE).

One command lasts 50 ms, or five native RK4 steps. We step the physics directly to avoid episode resets. Position is measured in pole lengths and time in units of $\sqrt{\ell/g}$. The state contains cart position, pole angle from upright and their velocities.

The controller chooses $u_t$ before it receives $y_t$. For the two normalized positions $p_t$ and $\theta_t$, the emulated sensor returns

$$
y_t = (\delta + u_t) [p_t,\theta_t]^\top + e_t, \qquad \|e_t\|_2 \leq \varepsilon.
$$

Noise enters after multiplication. With active sensing alone, setting $u_t=0$ removes both signals. A positive passive gain $\delta$ preserves the measurements at zero force.

## Controller design

The initial state radius is 0.034 and the command limit is one. The [selected model](reference_tables/selected_model.json) records the normalization, gains, closed-loop poles and upstream file hashes.

- **Cyclic controller.** Four observation steps precede 32 steering steps. We screened [16 choices of sampling interval and steering horizon](reference_tables/cyclic_candidates.csv). Both the reachability and observability matrices have rank four. Their smallest singular values are 0.068 and 0.330.
- **Observer.** We compared [nine pairs of Riccati weights](reference_tables/observer_candidates.csv). The observer updates at every step and keeps the command magnitude above a positive floor.

For each nominal design we halved the largest admissible $\sqrt{\varepsilon}$. This reduces the noise level by a factor of four. The robust design uses the combined disturbance budget for all four regimes.

| Design | Noise level | State bound | Input bound |
|---|---:|---:|---:|
| Cyclic at the common limit | 3.49 × 10⁻⁹ | 0.24459 | 0.55408 |
| Observer at the common limit | 3.49 × 10⁻⁹ | 0.20120 | 0.68342 |
| Observer at its nominal limit | 1.30 × 10⁻⁶ | 0.21732 | 0.70813 |
| Observer at its robust limit | 5.62 × 10⁻⁷ | 0.24594 | 0.72465 |

The bounds include the initial transient. We rounded them upwards after evaluating them at the unrounded noise levels.

## Recorded runs

| Experiment | Trials | Commands per trial | States used for the peak |
|---|---:|---:|---|
| [Active and passive sensing](experiments/sensing_mujoco/results/run_vector_v2_20260923) | 1,944 | 432 | 360–432 |
| [Policy comparison and disturbances](experiments/sensing_mujoco/results/run_floor_v1_20260923) | 1,098 | 720 | 648–720 |

Each window includes both endpoints. In each directory, `cases.csv` links a trial to `trajectories/<case_id>.npz`. Each file contains states, commands, observations and errors. The maxima over groups of trials are in `summary.csv`.

The first experiment starts at the origin or on one of the eight signed coordinate axes. The second uses the origin and two opposite initial tilts. Each starting point has six error histories. One is zero, four are constant or alternating errors on either channel, and one repeats a pair of blocks selected numerically for the cyclic controller. This history uses both channels. The angle-only pattern in the proof of (61) is a separate analytical construction. Both set steering errors to zero.

For the linear disturbance tests we add a vector of length $a\|x_t\|_2+w$ along the predicted next state. At a zero prediction it points along the positive pole-angle axis.

## Reading the figures

**Figure 2.** In panel (a), set $r=\alpha/\alpha_\star$ with $\alpha_\star=\sqrt{L_{\rm cyc}\varepsilon/Q_{\rm cyc}}$ at zero passive gain. After dividing (59) by $Q_{\rm cyc}\alpha_\star$, the terms are $r$ and $1/r$. The plot describes the bound before the input test. In panel (b), each symbol is a linear peak over 54 trials and the final two blocks. At and below the switch a fixed passive gain permits observation without probing.

**Figure 3.** The pole starts at a positive tilt and the cart-position error alternates at the switching threshold. The left panels compare the linear model and MuJoCo over the first four blocks. The right panels compare two sensors in MuJoCo over samples 360–396. The top row shows the state norm on a logarithmic scale. The bottom row shows the command divided by its limit, multiplied by 1,000 on the right. Each block starts with four measurements.

**Figure S1.** Panel (a) compares finite peaks at H = 32. For each controller, plant and noise level, take the maximum over all 18 matched trials. Repeat after excluding the selected two-block error for all three starting states, leaving 15 trials. Panel (b) holds the observer design fixed and varies the process disturbance. The robust bounds apply to the entire class.

**Figure S2.** Each integer horizon from 22 through 32 contributes a single point. Its vertical coordinate uses the larger of the phase-seven and phase-nine lower endpoints in [horizons.json](reference_tables/horizons.json), divided by the observer upper endpoint. This bound holds for every admissible constant probe. The horizontal coordinate is the larger of the two input upper bounds for the balanced probe at the common noise ceiling. Only the horizontal coordinate is specific to that probe. The last point is just inside the input limit. See [Tables S1 and S2](Cartpole_results.pdf).

The controller chooses the command before receiving the current output. This timing gives the factor $\lambda^2$ in the [analytical bounds](reference_tables/bounds.json) and in the cyclic [summary table](experiments/sensing_mujoco/results/run_vector_v2_20260923/summary.csv). The original run manifest is preserved for provenance. Its historical lower bounds use $\lambda$. The figures and the reported bounds are recomputed from the plant. The recorded states, commands and measured peaks are unchanged.

Ten comparisons of the periodic peak in the first odd block missed the original numerical tolerance. The largest absolute deviation was below 3 × 10⁻¹². Changing the [differentiation step](reference_tables/finite_differences.csv) changed command signs in nine of 18 trials at the smallest common noise level. The [group peak](reference_tables/sensitivity.json) increased by about 7%.

## Steering horizons in Proposition 10

For the fixed 50 ms model, [verify_horizons.py](verify_horizons.py) reads the same [matrices](reference_tables/selected_model.json) as the nominal comparison. It recomputes the pseudoinverses using Gram matrices for each horizon from 4 through 42. Each of four probes uses the same positive amplitude in all blocks. The steering sequence has minimum Euclidean norm for cancellation of the estimated state.

- Through 21 steps, even the initial-state contribution alone can exceed the unit input limit.
- At 22 steps the angle-only error at phase seven forces a normalized radius above 143.5 for every admissible amplitude. Balancing the upper bound gives a normalized radius below 145 and a maximum command below 0.999.
- From 23 through 42, the same phase gives a lower bound above 150. For 32 steps, phase nine gives a stronger bound above 273.
- From 43 onwards the eigenvector argument in Section 9.4 applies. Its threshold uses the four-step forced response norm and the bracket for the unstable eigenvalue. The final inequality is monotone in the horizon.

The [interval results](reference_tables/horizons.json) include the indices used in Table S2. Upper bounds use a noise ceiling of 3.494e-9, slightly above the common maximum. The values in the paper have been rounded outwards. The archived variable `d0` is the probe multiplier denoted by d_cyc in the paper. All simulations in Figures 2, 3 and S1 retain the original horizon of 32 wherever the cyclic policy is used.
