# Implementation/provenance correction after the first complete run

The first vector run completed all 1944 cases without a stopped trajectory.
It is preserved in `results/run_vector_v1_20260923`, including the exact
original computational sources in its `source/` directory. No case is removed.

An internal saved-data review found that the admission's `source` metadata
described the last candidate's sampling interval (0.2 s), while the selected
design, matrices, runner plant, saved time axis and all actual trajectories
used 0.05 s. Other physical-source parameters and hashes match. This is a
metadata bug; the raw v1 admission/manifest are deliberately not overwritten.
The driver now records its actual instantiated plant metadata; future admission
reports also identify the selected plant. The original admitted design is reused.

The driver also now reads every native 0.01 s endpoint and records limit events,
maximum cart position and maximum pole angle. It still holds exactly the same
command over five native RK4 steps; no mechanics, controller, sensor, bounds,
initial state, error history or selection rule changes. Native endpoint checks
do not claim an interval proof over the integrator's internal sub-stages.
Failure summaries now exclude nonfinite samples from finite peak reporting,
while the failed status and nonfinite arrays remain retained.

A clean run `run_vector_v2_20260923` repeats the identical frozen study with
these implementation corrections, not a new set of scientific cases. Compare
all physical/normalized state, command, observation and error arrays with v1;
report any numerical change. Never count the repeat as 1944 additional distinct
experimental conditions. A human proof/significance review remains necessary.

After the clean run, a negative software fixture found an all-NaN native-peak
summary edge case. The current driver now guards that failure-only summary and
records a partial native interval on an early stop. All actual v2 cases passed,
so this change affects no reported scientific result and requires only the
affected regression tests, not a third performance run. The exact executed
v2 computational sources are preserved in its `source/` directory and hashed
by its immutable manifest. Current-source and executed-source checks are distinct.
