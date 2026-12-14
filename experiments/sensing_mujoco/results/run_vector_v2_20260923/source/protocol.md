# Cart-pole simulation protocol — 23 September 2026

Status: prospective model/design admission, recorded before performance runs.
This is a new experiment; the earlier sourced-matrix studies remain immutable.

## Question and permitted interpretation

Illustrate the error/noise and passive-sensitivity predictions of the paper on
a linear surrogate of a published unstable mechanical system, then measure
transfer to its original nonlinear MuJoCo dynamics. This is simulation with an
explicitly emulated sensor, not hardware or identification of a natural sensor.
Finite trajectories do not prove an all-policy, infinite-history lower bound.
The paper's exact cyclic radius is algebraic; its numerical evaluation uses
floating point, not interval arithmetic.

## Source and adaptation

Use the unchanged single-pole XML and assets in DeepMind Control Suite
dm-control==1.0.34, with mujoco==3.3.7. Preserve source masses, geometry,
gravity, damping, native RK4 step and normalized command bound [-1,1].
Do not use the suite's full-state observation or reward as controller input.
State order is cart position, pole angle, cart velocity, pole angular velocity.
Source versions/hashes and initialization conventions go into SOURCE.md/manifest.

The measurement is y=(delta+u)*c^T*x+e, |e|<=epsilon, with gain coefficient one
by the declared sensor normalization. Noise is added AFTER multiplication.
Candidate scalar measurements, considered before performance runs, are cart
position and horizontal pole-tip position, both divided by source pole length.
For the nonlinear pole-tip channel the actual geometric value is p/L+sin(theta),
not its linearization. This introduces an additional stated model discrepancy.
The original source does not contain this control-dependent sensor.

## Stage A: model and design admission (no performance tuning)

1. Check the upright zero-input equilibrium, central-difference convergence,
   controllability, observability and a real discrete unstable eigenvalue.
2. Consider command/observation intervals equal to 1,5,10,20 native steps and
   steering horizons n,2n,4n,8n. Record ALL candidate results, including failures.
   Source mechanics and integration step do not change.
3. Evaluate observability conditioning and the symbolic block/input maps before
   committing an experimental domain. State normalization and fixed initial
   domain must be declared in a dated admission amendment before trajectories.
   Prefer a source-derived initialization scale, not a value selected from
   successful trajectories. Do not infer a Gaussian distribution from a box/ball.
4. The prospective design criterion is the largest certified noise range with
   both startup/recurrent inputs <=U and a separated post-first-block radius no
   larger than the fixed initial radius. Ties prefer shorter block duration,
   then cart-position sensing. This selects an implementation, not a new theorem.
5. If all useful domains fail, stop and report the obstruction. Do not silently
   shrink the initial domain after nonlinear failures or change physical models.

Budget: at most 32 map candidates (four intervals, four horizons, two outputs),
under five minutes of CPU time; n=4 uses all 256 joint error vertices. These
calculations are feasibility/design checks, not simulated statistical samples.

## Stage B: frozen performance study after admission

Use the selected model and fixed initial domain across noise levels/regimes.
Use a logarithmic noise sweep generated from the admitted upper noise level,
not hand-selected successful points. Compare delta=0 with a fixed positive
delta whose predicted probing crossover lies inside the sweep. The exact
generation rule and number of levels are frozen in the admission amendment.
The passive and active configurations are SENSOR ARCHITECTURES, not a claim
that one algorithm dominates another with the same information.

Use zero and signed coordinate-boundary initial states, zero/constant/alternating
bounded errors, and the two-block sequence attaining the linear cyclic radius.
Keep all failures, input violations, integrator warnings, rail contacts and
out-of-domain states. Do not clip the control to disguise an inadmissible run.
Stop failed trajectories safely and retain status/time/reason. Never treat a
stopped trajectory as a zero-error result. No learning, physical equipment,
external uploading or purchases are needed or authorized.

The driver has simulator truth for sensor synthesis and evaluation only.
Controller interface is command() before observe(y); it cannot access truth.
The error generator may use the precomputed linear worst-case certificate,
but the controller cannot. Identical declared initial states and error histories
are used for linear/nonlinear pairs. No resets occur inside a trajectory.

Metrics: exact linear cyclic radius, theorem lower bound, certified input maxima,
observed state/input peaks on a declared finite tail, linear/nonlinear mismatch,
and failure counts. Per-sample nonlinear transition residuals are measured, not
silently absorbed into the theorem's measurement-error bound. No fitted slope
or finite maximum is called an empirical proof of the minimax theorem.

Budget: no more than 2000 paired-policy trajectories, 20 blocks each, ten minutes
per batch; retain partial results on timeout. Run a small predeclared sentinel
batch first. A failed sentinel stops the full batch and triggers an explicit
amendment or failure report, not invisible parameter retuning.

## Publication and visualization

Two vector figures: noise-rate/crossover with analytic reference curves, and
matched linear/nonlinear time histories showing errors, gains and command limits.
Render a short split-screen MuJoCo video FROM SAVED TRACES, with explicit
"simulation / emulated sensor" labeling, true time/scale and declared showcase
selection before results. Magnified views must be labeled, never disguised as
physical motion. Include unfavorable regimes; no trajectory cherry-picking.
No generated-image model is used for data plots or experimental visuals.

Only actual computed results enter the manuscript. Preserve all proofs and the
theory-only snapshot. A model-dependent simulation does not remove the remaining
human proof/significance review or conference-specific release checks.
