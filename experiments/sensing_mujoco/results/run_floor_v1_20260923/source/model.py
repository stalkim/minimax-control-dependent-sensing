"""Unmodified DM Control cart-pole and its local discrete linear surrogate.

This module exposes simulator truth to the experiment driver, not to a
controller. The driver must construct and pass only its declared observations.
The exact linear surrogate and the nonlinear transfer model are distinct plants.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Iterable
import xml.etree.ElementTree as ET

import numpy as np


STATE_NAMES = ("cart_position", "pole_angle", "cart_velocity", "pole_angular_velocity")
STATE_UNITS = ("m", "rad", "m/s", "rad/s")
CART_OUTPUT = np.array([1.0, 0.0, 0.0, 0.0])
FD_STEPS = (1e-3, 3e-4, 1e-4, 3e-5)


def _bytes(value: str | bytes) -> bytes:
    return value.encode("utf-8") if isinstance(value, str) else bytes(value)


def _state(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (4,) or not np.all(np.isfinite(result)):
        raise ValueError("state must be a finite vector of shape (4,)")
    return result


class CartpolePlant:
    """Published single-pole XML, with zero-order-held normalized commands.

    ``control_interval`` changes the observation/command interval only: native
    integration timestep, integrator, masses, damping and all assets are intact.
    ``map`` resets the instance; use a separate instance for an ongoing run.
    """

    def __init__(self, control_interval: float = 0.01):
        from dm_control.suite import cartpole

        self._cartpole = cartpole
        self.xml, self.assets = cartpole.get_model_and_assets(num_poles=1)
        self.physics = cartpole.Physics.from_xml_string(self.xml, self.assets)
        xml_root = ET.fromstring(self.xml)
        pole_geom = xml_root.find("./default/default[@class='pole']/geom")
        endpoints = np.fromstring(pole_geom.attrib["fromto"], sep=" ").reshape(2, 3)
        self.pole_length = float(np.linalg.norm(endpoints[1] - endpoints[0]))
        self.gravity_magnitude = float(np.linalg.norm(self.physics.model.opt.gravity))
        self.natural_time = float(np.sqrt(self.pole_length / self.gravity_magnitude))
        if (self.physics.model.nq, self.physics.model.nv, self.physics.model.nu,
                self.physics.model.na) != (2, 2, 1, 0):
            raise ValueError("expected the published single-pole, direct-actuation model")
        self.native_dt = float(self.physics.timestep())
        interval = float(control_interval)
        if not np.isfinite(interval) or interval <= 0:
            raise ValueError("control_interval must be finite and positive")
        ratio = interval / self.native_dt
        self.substeps = int(round(ratio))
        if self.substeps < 1 or not np.isclose(ratio, self.substeps, rtol=0, atol=1e-10):
            raise ValueError("control_interval must be an integer multiple of native dt")
        self.control_interval = self.substeps * self.native_dt
        self.control_bounds = self.physics.model.actuator_ctrlrange[0].copy()
        if not np.array_equal(self.control_bounds, [-1.0, 1.0]):
            raise ValueError("source normalized command limits unexpectedly changed")
        self.reset(np.zeros(4))

    def reset(self, state: np.ndarray) -> np.ndarray:
        state = _state(state)
        self.physics.reset()
        with self.physics.reset_context():
            self.physics.data.qpos[:] = state[:2]
            self.physics.data.qvel[:] = state[2:]
            self.physics.data.ctrl[:] = 0.0
        return self.state()

    def state(self) -> np.ndarray:
        """Full simulator state for driver logging; never a sensor observation."""
        return np.concatenate((self.physics.data.qpos, self.physics.data.qvel)).copy()

    def step(self, command: float) -> np.ndarray:
        """Hold one scalar command; reject, rather than silently clip, violations."""
        command_array = np.asarray(command, dtype=float)
        if command_array.shape != ():
            raise ValueError("command must be scalar")
        command = float(command_array)
        if not np.isfinite(command) or not self.control_bounds[0] <= command <= self.control_bounds[1]:
            raise ValueError("command must be finite and inside the source [-1, 1] range")
        self.physics.set_control(np.array([command]))
        self.physics.step(nstep=self.substeps)
        result = self.state()
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("nonfinite MuJoCo state")
        return result

    def map(self, state: np.ndarray, command: float) -> np.ndarray:
        self.reset(state)
        return self.step(command)

    def output_vector(self, channel: str = "cart") -> np.ndarray:
        """Jacobian of a geometric scalar; active gain/noise belong to the driver."""
        if channel == "cart":
            return CART_OUTPUT.copy()
        if channel == "tip":
            return np.array([1.0, self.pole_length, 0.0, 0.0])
        raise ValueError("output channel must be 'cart' or 'tip'")

    def geometric_output(self, state: np.ndarray, channel: str = "cart") -> float:
        """Physical geometric scalar in metres, before an emulated sensing gain."""
        state = _state(state)
        if channel == "cart":
            return float(state[0])
        if channel == "tip":
            return float(state[0] + self.pole_length * np.sin(state[1]))
        raise ValueError("output channel must be 'cart' or 'tip'")

    def source_metadata(self) -> dict:
        """Versions, exact loaded source hashes and compiled physical parameters."""
        model = self.physics.model
        return {
            "source": "DeepMind Control Suite, cartpole/balance, single pole",
            "source_url": "https://github.com/google-deepmind/dm_control",
            "license": "Apache-2.0",
            "versions": {name: importlib.metadata.version(name)
                         for name in ("dm-control", "mujoco", "numpy", "scipy")},
            "xml_sha256": hashlib.sha256(_bytes(self.xml)).hexdigest(),
            "asset_sha256": {name: hashlib.sha256(_bytes(value)).hexdigest()
                             for name, value in sorted(self.assets.items())},
            "cartpole_python_sha256": hashlib.sha256(
                Path(self._cartpole.__file__).read_bytes()).hexdigest(),
            "native_dt": self.native_dt,
            "control_interval": self.control_interval,
            "native_substeps_per_command": self.substeps,
            "integrator_enum": int(model.opt.integrator),
            "gravity": model.opt.gravity.tolist(),
            "pole_length_m": self.pole_length,
            "natural_time_s": self.natural_time,
            "state_scale_diagonal": [self.pole_length, 1.0,
                                     self.pole_length / self.natural_time, 1.0 / self.natural_time],
            "body_mass": model.body_mass.tolist(),
            "body_inertia": model.body_inertia.tolist(),
            "joint_damping": model.dof_damping.tolist(),
            "joint_range": model.jnt_range.tolist(),
            "actuator_gear": model.actuator_gear.tolist(),
            "control_bounds": self.control_bounds.tolist(),
            "state_names": list(STATE_NAMES),
            "state_units": list(STATE_UNITS),
            "adaptations": ["deterministic driver initial states instead of suite random reset",
                            "held-command observation interval may exceed native dt",
                            "suite full-state observation and reward are not controller inputs"],
        }


@dataclass(frozen=True)
class Linearization:
    """Finite-difference Jacobian, subsequently treated as a fixed linear model.

    The numerical derivative is not an interval certificate of the nonlinear
    system. ``step`` defines the exact *mathematical* surrogate with these stored
    coefficients; floating-point evaluations still have rounding error.
    """

    A: np.ndarray
    b: np.ndarray
    c: np.ndarray
    control_interval: float
    diagnostics: dict

    def step(self, state: np.ndarray, command: float) -> np.ndarray:
        state = _state(state)
        command_array = np.asarray(command, dtype=float)
        if command_array.shape != () or not np.isfinite(command_array):
            raise ValueError("command must be a finite scalar")
        return self.A @ state + self.b * float(command_array)

    def as_dict(self) -> dict:
        return {"A": self.A.tolist(), "b": self.b.tolist(), "c": self.c.tolist(),
                "control_interval": self.control_interval, "diagnostics": self.diagnostics}


def _jacobian(plant: CartpolePlant, step: float) -> np.ndarray:
    result = np.empty((4, 5))
    for j in range(5):
        z = np.zeros(5)
        z[j] = step
        result[:, j] = (plant.map(z[:4], z[4]) - plant.map(-z[:4], -z[4])) / (2 * step)
    return result


def linearize(plant: CartpolePlant, steps: Iterable[float] = FD_STEPS,
              convergence_rtol: float = 1e-7, output: str = "cart") -> Linearization:
    """Central differences at the upright zero-input equilibrium, no fitting.

    Check four decreasing perturbations and use the finest Jacobian. Numerical
    rank/conditioning are reported for the four-sample cart-position record.
    A failed derivative convergence or rank gate raises, rather than retunes.
    """
    steps = np.asarray(tuple(steps), dtype=float)
    if (steps.ndim != 1 or len(steps) < 2 or not np.all(np.isfinite(steps))
            or np.any(steps <= 0) or np.any(steps > 1) or np.any(np.diff(steps) >= 0)):
        raise ValueError("provide at least two decreasing positive FD steps no larger than 1")
    if not np.isfinite(convergence_rtol) or convergence_rtol <= 0:
        raise ValueError("convergence_rtol must be finite and positive")
    equilibrium = plant.map(np.zeros(4), 0.0)
    if np.linalg.norm(equilibrium, ord=np.inf) > 1e-14:
        raise ValueError("source upright zero-input state is not an equilibrium")
    jacobians = [_jacobian(plant, h) for h in steps]
    derivative_changes = [float(np.linalg.norm(current - previous, ord=np.inf)
                                / max(1.0, np.linalg.norm(current, ord=np.inf)))
                          for previous, current in zip(jacobians[:-1], jacobians[1:])]
    if derivative_changes[-1] > convergence_rtol:
        raise ValueError("finite-difference convergence gate failed")
    A, b = jacobians[-1][:, :4].copy(), jacobians[-1][:, 4].copy()
    c = plant.output_vector(output)
    reachability = np.column_stack([np.linalg.matrix_power(A, j) @ b for j in range(4)])
    observability = np.row_stack([c @ np.linalg.matrix_power(A, j) for j in range(4)])
    reach_rank = int(np.linalg.matrix_rank(reachability))
    observe_rank = int(np.linalg.matrix_rank(observability))
    eigenvalues = np.linalg.eigvals(A)
    unstable = [float(value.real) for value in eigenvalues
                if abs(value.imag) <= 1e-10 and value.real > 1.0 + 1e-10]
    diagnostics = {
        "method": "central differences of held-command MuJoCo transition at zero",
        "output_channel": output,
        "fd_steps": steps.tolist(), "fd_relative_changes": derivative_changes,
        "fd_convergence_tolerance": convergence_rtol,
        "equilibrium_residual_inf": float(np.linalg.norm(equilibrium, ord=np.inf)),
        "controllability_rank": reach_rank, "observability_rank": observe_rank,
        "controllability_condition_2": float(np.linalg.cond(reachability)),
        "observability_condition_2": float(np.linalg.cond(observability)),
        "observability_inverse_norm_2": float(np.linalg.norm(np.linalg.inv(observability), 2))
        if observe_rank == 4 else None,
        "real_unstable_eigenvalues": unstable,
        "eigenvalues_real_imag": [[float(z.real), float(z.imag)] for z in eigenvalues],
        "scope": "numerical local model-admission check; not a robust or nonlinear certificate",
    }
    plant.reset(np.zeros(4))
    if reach_rank != 4 or observe_rank != 4 or not unstable:
        raise ValueError("linear model-admission gate failed: " + json.dumps(diagnostics))
    return Linearization(A, b, c, plant.control_interval, diagnostics)


def preflight_intervals(intervals: Iterable[float] = (0.01, 0.05, 0.1, 0.2),
                        outputs: Iterable[str] = ("cart", "tip")) -> list[dict]:
    """Small model-admission diagnostic only, not a performance experiment."""
    records = []
    for interval in intervals:
        plant = CartpolePlant(interval)
        for output in outputs:
            surrogate = linearize(plant, output=output)
            records.append({"control_interval": plant.control_interval,
                            "output_channel": output,
                            "native_dt": plant.native_dt,
                            "linearization": surrogate.as_dict()})
    return records


if __name__ == "__main__":
    print(json.dumps({"source": CartpolePlant().source_metadata(),
                      "preflight": preflight_intervals()}, indent=2, allow_nan=False))
