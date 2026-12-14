# Cart-pole design and numerical checks

Accompanying material for *Minimax Regulation Limits with Control-Dependent Sensing* by Stanislav Kim and Anton Pyrkin. This note gives the numerical settings and intermediate results for Section 9. The files named below use the original experiment identifiers. `floor` denotes the observer with a minimum command magnitude.

## Model

The single-pole balance task comes from [DeepMind Control Suite 1.0.34](https://github.com/google-deepmind/dm_control/releases/tag/1.0.34). The nonlinear simulations use MuJoCo 3.3.7. The cart and pole masses are 1 and 0.1 kg, pole length is 1 m and gravity is 9.81 m/s². Commands are held for five native RK4 steps of 0.01 s. The state is read from the simulator for logging. Only the two emulated measurements reach the controller. Position is normalized by pole length and time by the square root of length divided by gravity. The matrices, coordinate order, gains, poles and upstream hashes appear in `reference_tables/selected_model.json`.

Central differences used steps 10⁻³, 3·10⁻⁴, 10⁻⁴ and 3·10⁻⁵. At the selected hold interval of 0.05 s the last two Jacobians differ by about 6.79·10⁻¹⁰ in the relative infinity norm used by the search. The unstable eigenvalue is approximately 1.215664. With a pseudoinverse cutoff of max(rows, columns) times binary64 machine epsilon times the largest singular value, both ranks are four.

| Matrix | Smallest singular value | Cutoff |
|---|---:|---:|
| Reachability, H = 32 | 0.068190 | 8.51·10⁻¹³ |
| Observability, four samples and two outputs | 0.329967 | 3.91·10⁻¹⁵ |

## Designs and input constraints

The 16 cyclic choices and nine observer choices appear in `reference_tables/cyclic_candidates.csv` and `reference_tables/observer_candidates.csv`. The chosen cyclic design has Q = 1.2300215765 and L = 16815.0566608, giving d₀ = 116.9210758011. On the active-only branch the ratio ε/α at the common cap is 5.055·10⁻⁷. With unit pole length this limits each downstream-error component after normalization to approximately 5.06·10⁻⁷ m or rad. These units describe the simulated sensor model. Dividing by a vanishing gain is undefined.

Both Riccati equations use identity state weights. The chosen regulator input weight is 0.1 and the dual output weight is 0.1 I₂. The spectral radii of A+bK and A−LC are approximately 0.884 and 0.855. The observer multiplier d_f is 4.8079898226. The numerical design sums 288 terms, uses a geometric tail with block length 48 and multiplies gain estimates by 1+10⁻¹⁰. The archived design values include the following.

| Gain | State | Command |
|---|---:|---:|
| M | 5.89175 | 20.06077 |
| a | 1.54809 | 2.02572 |
| b | 35.78689 | 62.89798 |
| c | 127.88402 | 94.52860 |

| Design | Noise level (approximate) | State bound | Input bound |
|---|---:|---:|---:|
| Cyclic at the common cap | 3.49323·10⁻⁹ | 0.24459 | 0.55408 |
| Observer at the common cap | 3.49323·10⁻⁹ | 0.20120 | 0.68342 |
| Observer at its own nominal cap | 1.30412·10⁻⁶ | 0.21732 | 0.70813 |
| Observer at its robust cap | 5.61637·10⁻⁷ | 0.24594 | 0.72465 |

The state and input columns are rounded upwards from floating-point evaluations at the full-precision design levels. They bound the transient as well as later times. The common-cap cyclic input estimates are 0.55407293 initially and 0.04799868 in later blocks. At the robust cap, a_test ≈ 9.77448·10⁻⁴, w_test ≈ 2.90791·10⁻⁵ and β = 0. The normalized input budget is U = 1 and the initial radius is X = 0.034.

## Independent comparison

The nominal coefficients in units of √ε are 0.541805 for the lower bound across policies, 14.886424 for the observer upper bound, 273.150322 for the explicit periodic cyclic excursion and 287.630892 for the cyclic upper bound. The ratio of the two upper coefficients is about 19.32. The ratio of the periodic excursion coefficient to the observer upper coefficient is about 18.34896. These numbers represent different comparisons. The latter is a numerical evaluation of a lower bound, not a measurement of the exact ratio. Six blocks give the recurring norm 0.01614414728 at the common cap, with an absolute discrepancy below 1.5·10⁻¹² at all three odd-block phase-nine samples.

The independent script `verify_comparison.py` treats the five archived matrix and gain arrays as exact binary64 rationals and applies interval arithmetic with integer endpoints on a 10⁻¹⁸⁰ grid. It encloses d₀ in [116.92, 116.93] and d_f in [4.807, 4.809], for every positive ε up to 3.494·10⁻⁹. It checks the Gram inverses, an eigenvalue between 1.21 and 1.22 and a Frobenius norm below 0.487 for the 48th power of the augmented matrix. The 288-term sums and enclosed tails imply input bounds below 0.56 and 0.69, respectively. The periodic coefficient exceeds 273 and the observer upper coefficient is below 15. The strict ratio bound 273/15 = 18.2 is for real-arithmetic policies on this fixed linear model. See `comparison_certificate.json`.

## Reading the plots

1. The horizontal axis divides ε by ε₄ = ε_max/100. The two upper curves come from the optimized cyclic bounds. Symbols give the finite-window peaks on the linear model. Some markers are staggered where curves coincide. Panel (b) uses 100 |P_M − P_L| / P_L, where each peak is the maximum over the last two blocks and the same 54 initial-state/error pairs. At the smallest level the active and passive-assisted MuJoCo peaks are 1.6145·10⁻⁴ and 8.4988·10⁻⁶. The largest relative gap across the 18 groups is about 0.02206%. The largest one-step model residual is 1.22·10⁻⁴.
2. The time axes show the sample index. Each step corresponds to 50 ms. Lines show all linear samples. Symbols show MuJoCo every 11 steps in the overview and every four in the detail, starting at offsets zero for active-only and five or two samples for passive-assisted sensing. The four observation steps begin each 36-step block. There are 433 states and 432 held commands. The factor 10³ applies only to the lower right ordinate.
3. Panel (a) divides ε by the common cap and radii or peaks by √ε. The linear cyclic peaks are about 273.16 in these units. The linear observer peaks range from 2.46 to 3.11. The ratios of the observer and cyclic group peaks range from 0.90 to 1.14% on the linear plant and 0.90 to 1.15% in MuJoCo. For a positive initial tilt and alternating cart-position error at the common cap, maximum absolute input over the first block is 0.370 for the cyclic policy and 0.647 for the observer. The respective final-window root-mean-square values are 0.00744 and 0.000316. Panel (b) isolates the four linear residual regimes. It divides ε by the robust cap and uses unscaled peaks. Markers for the two values of a alternate to separate nearly coincident curves. The nominal peak decreases from 2.12·10⁻³ to 2.10·10⁻⁵ across four decades. With both disturbances it decreases from 2.70·10⁻³ to 1.38·10⁻³. The additional 90 nominal nonlinear trials at extended levels are retained in the scenario tables.

## Numerical sensitivity

Ten of 972 checks of the directional periodic peak exceeded the original tolerance 10⁻¹² + 10⁻⁸ times the absolute prediction, all in the first odd block. The largest absolute deviation was 2.311·10⁻¹². This comparison tests numerical reproduction of the predicted excursion. No sampled linear state or command exceeded its applicable analytical bound in the observer campaign.

Changing the differentiation step from 3·10⁻⁵ to 10⁻⁴ changed the cyclic and observer upper coefficients by relative amounts of 3.28·10⁻⁹ and 4.99·10⁻¹⁰. At the smallest shared level, nine of 18 trials exhibited command sign changes, with 2,407 differing signs among 12,960 command samples. The group peak changed from 1.67776·10⁻⁶ to 1.79804·10⁻⁶, a relative increase of 7.17%. The observer's discontinuous minimum-input rule accounts for the sensitivity of the histories.
