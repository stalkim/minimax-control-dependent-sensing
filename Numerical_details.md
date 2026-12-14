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

The first experiment starts at the origin or on one of the eight signed coordinate axes. The second uses the origin and two opposite initial tilts. Each starting point has six error histories. One is zero, four are constant or alternating errors on either channel, and one repeats a pair of blocks chosen for the cyclic controller. That last history has zero error during steering.

For the linear disturbance tests we add a vector of length $a\|x_t\|_2+w$ along the predicted next state. At a zero prediction it points along the positive pole-angle axis.

## Reading the figures

**Figure 1.** Each peak is the maximum over 54 trials and the final two blocks. Below the vertical line the passive channel lets the controller switch off the probe. Dividing the active peak by the passive peak shows the effect on each model.

**Figure 2.** One positive initial tilt and alternating cart-position error at the threshold. On the left both models use active sensing. On the right both sensors run in MuJoCo. The right command scale is multiplied by 1,000.

**Figure 3.** The [interval calculation](verify_comparison.py) bounds the two worst-case radii on the nominal linear plant. In units of $\sqrt{\varepsilon}$, the observer radius lies between 0 and 15 and the cyclic radius between 273 and 288. The cyclic-to-observer ratio therefore exceeds 18.2.

Panel (b) compares finite peaks. For each controller, plant and noise level, take the maximum over all 18 matched trials. Repeat after excluding the two-block error for all three starting states, leaving 15 trials. Panel (c) holds the observer design fixed and varies the process disturbance. The robust bounds apply to the entire class.

The [paper bounds](reference_tables/bounds.json) use the factor $\lambda^2$ implied by the measurement delay. The original run summaries retain the earlier $\lambda$ formula. This difference affects only the analytical lower curves. The plotting code recomputes them from the plant.

Ten comparisons of the periodic peak in the first odd block missed the original numerical tolerance. The largest absolute deviation was below 3 × 10⁻¹². Changing the [differentiation step](reference_tables/finite_differences.csv) changed command signs in nine of 18 trials at the smallest common noise level. The [group peak](reference_tables/sensitivity.json) increased by about 7%.
