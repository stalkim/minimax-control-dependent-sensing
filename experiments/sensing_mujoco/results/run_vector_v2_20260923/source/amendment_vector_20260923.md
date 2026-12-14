# Prospective amendment: two position channels

Recorded after scalar **map admission only**, before any performance trajectory.
The complete scalar admission is preserved in
`results/admission_v1_20260923/admission.json`: 6 admitted and 26 initial-input
rejections. Its best sufficient noise cap is 1.26215e-11. The scalar cyclic
implementation is therefore not a compelling practical demonstration here.
This is a limitation of that implementation/certificate, not an impossibility
result for cart-pole regulation. No physical parameters or initial ball change.

Use two position channels, cart position divided by source pole length and
the pole joint angle, sharing the gain delta+u. The source exposes cart position
and sine/cosine of pole angle; the angle is locally recoverable from the latter.
In the declared local domain use the unwrapped joint angle. Error is a
two-dimensional Euclidean ball of radius epsilon at every observation, added
after the gain. This is still an explicitly emulated sensor, not a stock sensor
in the source task. State normalization remains D=diag(L,1,L/t_g,1/t_g),
t_g=sqrt(L/g); initial states satisfy ||D^-1 x0||<=X=0.034, the source balance
reset angle scale, adapted to a deterministic ball rather than its distribution.

The main vector-output theorem applies to the linear surrogate. The exact
SISO sign-vertex radius proposition does **not** apply to this product of
two-dimensional balls. Use O^dagger for the stacked observability matrix.
For M_i=[P_i T_N,T_i], a valid separated upper coefficient is
L_cyc=max_i sum_s ||M_i[:,2s:2s+2]||_2; Q=max_i||z_i||_2.
Thus R_up=Q alpha+L_cyc epsilon/(delta+alpha). Row input supports are sums
of Euclidean norms over the same two-column blocks. These formulas follow
by blockwise triangle inequalities and Euclidean-ball support; no numerical
optimization is asserted to provide an exact worst-case radius.

Admission repeats the original four sampling intervals and four steering
horizons, now for this one output map: sixteen candidates, all retained.
Set beta=sqrt(L_cyc/Q), alpha=beta sqrt(epsilon) when delta=0. Use the
unchanged initial/recurrent command and R_up<=X/2 margin rules from admit.py.
Select largest admitted epsilon_top, ties shorter physical block length.
Also record reconstruction and steering right-inverse residuals. This is a
finite implementation-design calculation, not post hoc trajectory selection.

If admitted, freeze nine epsilon values epsilon_top*10^(-k/2), k=0,...,8;
delta_passive=sqrt(L_cyc*(epsilon_top/100)/Q), active delta=0.
Use alpha=max(0,sqrt(L_cyc*epsilon/Q)-delta). Evaluate both regimes' startup
and recurrent command bounds separately before running either. Twelve blocks
per case; report finite tail over the last two complete blocks, not a limsup.

Initial states: zero and +/-X times each of the four coordinate vectors.
Error histories: zero; constant +e1/-e1/+e2/-e2; alternating +e1/-e1 and
+e2/-e2 by sample. All nonzero errors have norm epsilon. In addition use one
two-block feasible adversarial witness per regime/epsilon, generated only from
its linear block maps by the same deterministic directional iteration (no
claim of global optimality). Each such history is replayed on both plants.
Total 9*9*8*2*2=2592 exceeds the original budget, so reduce the error set to
zero, constant e1, constant e2, alternating e1, alternating e2, witness:
9*9*6*2*2=1944 trajectories, within the original cap. Signed initial states
retain direction coverage; this finite deterministic set is not statistical.

Sentinels: top and bottom epsilon, initial +/-X e_theta, all six errors,
both regimes and both plants (96 cases, included in the full case set).
Any hard command violation, nonfinite state, simulator warning, rail-limit
activation (|p|>=1.8), or departure from |theta|<pi/2 stops that case and
the expansion to the full batch. Record failures instead of clipping inputs.
Nonlinear residuals are measured separately, never added silently to epsilon.

Showcase fixed in advance: middle epsilon (k=4), initial +X e_theta,
alternating e1, both plants and both sensing regimes. Four matched traces,
with no magnification of rendered physical motion. Linear theory curves must
not be attached to nonlinear trajectories as guarantees.
