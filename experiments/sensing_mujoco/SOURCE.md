# Published cart-pole model and admission scope

This module uses the **single-pole continuous cartpole/balance model from
DeepMind Control Suite**, without editing its XML, assets, masses, damping,
inertias, gravity, actuator, limits, native integration timestep or integrator.
It is a benchmark simulation, not data from a physical cart-pole experiment.

Primary sources, checked 23 September 2026:

- Tassa et al., [DeepMind Control Suite](https://arxiv.org/abs/1801.00690).
- Official [cartpole.py](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/cartpole.py)
  and [cartpole.xml](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/cartpole.xml).
- Official [Apache-2.0 license](https://github.com/google-deepmind/dm_control/blob/main/LICENSE).
- Installed release [dm-control 1.0.34](https://pypi.org/project/dm-control/1.0.34/).

The mutable upstream links are for reading. The reproducibility pin is the
installed package version together with the exact loaded-source hashes below.
No upstream file is copied or modified in this module; the loader calls
`dm_control.suite.cartpole.get_model_and_assets(num_poles=1)` and
`cartpole.Physics.from_xml_string(xml, assets)`.

## Dependency and source pins

Tested Python 3.10 environment: `dm-control==1.0.34`, `mujoco==3.3.7`,
`numpy==1.26.4`, `scipy==1.11.4`.

| Loaded source | SHA256 |
|---|---|
| cartpole.xml | `b1d184ffa2f74260a6ad3113cbf6f539a048055fcf735b7ca2dbe426dd66fc22` |
| cartpole.py | `484bd4b71ed36bd44e8ebff850dab1475e6e2a1ac9c8b30296909332d5f682d8` |
| common/materials.xml | `83ee4f7d3f0c9b3003ad121c2c35169a32a922c437321278f27db60d577ccfac` |
| common/skybox.xml | `71db77c7c88dd4e1b54eb394deecfba673bbf539d110de68aa229dee00abf107` |
| common/visual.xml | `1e338ca511de35b902c4ca944d857c23fe4e7a5aea46a475cdc317dd454245b0` |

`CartpolePlant.source_metadata()` returns actual runtime versions, all these
hashes, compiled inertias and other physical parameters. A study manifest must
retain this metadata rather than relying only on the web links.

## Parameters inherited from the source

The native timestep is 0.01 s with RK4 integration. Cart mass is 1 kg; pole
mass is 0.1 kg. The pole capsule's centreline endpoints are 1 m apart, with
radius 0.045 m; compiled inertia is used, not an invented point-mass pendulum.
Cart and pole joint damping are respectively `5e-4` and `2e-6` in the source
joint coordinates. Gravity is the compiled MuJoCo default 9.81 m/s^2.
The slider has its original soft joint limits at -1.8 and 1.8 m. The source
disables contacts; this wrapper changes neither contact nor limit settings.
The motor has gear 10 and normalized command range [-1,1]. The wrapper
rejects commands outside that range instead of silently clipping them.

State order is `[cart_position, pole_angle, cart_velocity, pole_angular_velocity]`,
in `[m, rad, m/s, rad/s]`. Pole angle zero means upright. From source length
`L=1 m` and `t_g=sqrt(L/g)`, the metadata also provides the dimensional scale
`D=diag(L,1,L/t_g,1/t_g)` for a driver choosing normalized state `x=D z`.
Any reported norm/condition number must identify physical or normalized
coordinates; scaling is not a change to the mechanics.

The original balance task initializes cart position uniformly in [-0.1,0.1],
pole angle in [-0.034,0.034], and each initial velocity as 0.01 times a normal
random variable. These do **not** define a deterministic Euclidean initial
ball. A bounded initial ball and its relation to those source scales must be
declared separately in the experiment protocol. The wrapper does not reuse
the task's reward, full-state observation or random reset as controller data.

## Exact linear surrogate versus nonlinear transfer

`CartpolePlant(control_interval)` holds the command for an integer number of
native steps. Its default interval is the original 0.01 s. Longer observation
intervals are a declared experimental adaptation, not a change of integrator.

`linearize(plant, output="cart")` differentiates one held-command transition
at the upright, zero-input equilibrium. It uses central differences with
decreasing steps `(1e-3,3e-4,1e-4,3e-5)` in the stated coordinates and checks
convergence before admitting the result. The finest Jacobian is returned.
This is a numerical derivative, not a continuous-time analytic linearization,
an interval certificate or an identified model from fitted trajectories.

The returned fixed matrices define a separate linear surrogate `x+=A x+b u`.
The paper's exact-model theorems apply to that mathematical model when all
other assumptions are satisfied. Simulated floating-point trajectories still
have numerical rounding error. The nonlinear MuJoCo model is a distinct
transfer test; its linearization residual, joint-limit action or nonlinear
output residual must not be hidden inside a declared measurement-error bound.

The default scalar is cart position, with `c=[1,0,0,0]`. A prospectively declared
alternative is the horizontal pole-tip coordinate `p+L*sin(theta)`, whose local
Jacobian is `c=[1,L,0,0]`. `plant.geometric_output` supplies the nonlinear scalar;
`plant.output_vector` supplies its upright Jacobian. Tip geometry is checked
against MuJoCo body poses in a software test. Neither scalar is naturally
control-dependent: any subsequent multiplication by `delta+gamma*u` is an
**emulated active sensing channel**, not a sensor provided by Control Suite.
Bounded additive errors must be added after the gain if the declared model
is `y=(delta+gamma*u)*h(x)+e`.

## Bounded admission preflight, before controller trajectories

The prospectively declared intervals were 0.01, 0.05, 0.1 and 0.2 s, with both
cart and tip scalars. All eight cases have numerical controllability and
observability rank four and a real eigenvalue above one. Finest-pair relative
derivative changes were at most `1.4e-9` (gate `1e-7`). In physical coordinates:

| Interval (s) | Real unstable eigenvalue | cond_2(O), cart | cond_2(O), tip |
|---|---:|---:|---:|
| 0.01 | 1.039831 | 12920955.4 | 1231445.6 |
| 0.05 | 1.215664 | 107731.3 | 10461.0 |
| 0.10 | 1.477839 | 15213.6 | 1598.0 |
| 0.20 | 2.184009 | 2861.2 | 501.1 |

`O=col(c,cA,cA^2,cA^3)`. The native interval has severe reconstruction
amplification despite full rank. Longer intervals improve this conditioning
but allow more unstable growth. These facts do not select a final controller,
noise level or winning trajectory. Root's separately declared admissibility
criterion must assess the complete block policy before performance runs.
No controller comparison, trajectory sweep or paper figure was run here.

## API and checks

- `CartpolePlant(interval)`: unmodified source mechanics, held-command interval.
- `reset(x)`, `state()`, `step(u)`: explicit simulator truth API for the driver.
- `map(x,u)`: reset then advance; do not call on an ongoing trajectory instance.
- `linearize(plant, output="cart"|"tip")`: A,b,c and admission diagnostics.
- `Linearization.step(x,u)`: fixed-matrix surrogate, without clipping.
- `preflight_intervals()`: the eight small admission checks above, no policy.

From the project root:

```sh
MUJOCO_GL=disable .venv-sensing-sim/bin/python -m unittest discover -s experiments/sensing_mujoco -p test_model.py -v
MUJOCO_GL=disable .venv-sensing-sim/bin/python experiments/sensing_mujoco/model.py
```

Five software/model-admission tests pass. Their small manufactured perturbations
check implementation and local derivatives only; they are not publication
performance evidence and do not prove any lower bound or nonlinear stability.
