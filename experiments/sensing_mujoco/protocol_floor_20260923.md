# Prospective robust-floor study

The author requests removing fragile exact-model assumptions where defensible
and reducing the large constructive/minimax-bound gap. Preserve all previous
code/data. No claim that a new controller principle is being invented.

## Mathematical and design admission, before performance trajectories

Keep the published mechanics, selected interval 0.05 s, normalized state,
two-position output C, input U=1 and initial ball X=0.034 from the prior run.
Consider ONLY active-only sensing y=u Cx+e for the new controller; the previous
passive study is unchanged. A floor on |u| does not handle cancellation at
u=-delta when delta>0, so do not silently reuse it for that case.

Use causal observer feedback v=K*xhat, u=sign_+(v)*max(|v|,alpha), with
sign_+(0)=+1, and xhat_next=A*xhat+b*u+L*(y/u-C*xhat).
The actual floored input enters the observer; output y_t never enters u_t.
The floor perturbation has magnitude at most alpha, normalized sensor error
at most epsilon/alpha. There is no silent input saturation: reject if |u|>U.

Compute infinite-horizon convolution upper bounds using a finite sum and an
explicit geometric remainder based on ||F^m||<1 for the augmented Schur matrix.
Record all intermediate/initial/input gains. These are floating-point
evaluations of mathematical sufficient bounds, not interval arithmetic.
Admit additive disturbances and relative residuals
||d_t|| <= a*||x_t|| + beta*|u_t| + w by an explicit small-gain condition.
Disturbance sequences need not be stochastic, independent, or time invariant.

Gains: discrete Riccati feedback with state cost I4 and scalar input weights
0.1,1,10; dual Riccati observer with state weight I4 and output weights
0.1,1,10 times I2. These are a finite, explicitly declared tuning grid in
natural coordinates, not physical parameters or a claimed probabilistic model.
Keep all nine candidates and select maximum certified epsilon cap subject to
all-time command bound and recurrent state radius <=X/2, with a factor-two
margin in sqrt(epsilon), as in the previous design convention. Tie: smaller
upper-bound coefficient. Stop if no candidate has a useful admitted range.

No trajectory performance enters gain selection. Additional gains/designs
require a separate documented amendment, not invisible outcome-based tuning.
Budget: nine matrix candidates, at most 4096 powers per candidate, <2min.

## Frozen numerical checks after successful admission

First compare nominal certificates and all-policy lower bounds on the SAME
old noise interval/model/norm. Improvements in a sufficient upper bound are
not measurements of the unknown exact minimax optimum.
Fix noise levels, disturbance/mismatch levels, histories and failure handling
in an admission record BEFORE performance runs. Retain the old controller as
reference wherever its certified domain permits it; no out-of-domain failures
may be sold as a fair performance win. Nonlinear MuJoCo transfer is still a
separate test unless a uniform analytical residual bound is actually proved.
Do not use tiny software fixtures as manuscript experimental evidence.

Performance budget: <=1200 trajectories, <=2000 steps each, <=10min per batch.
Sentinel-first, failure retention, actual-source hashes, no clipping/truth input.
No hardware, public upload, or claim of global bounded-input stabilization.
