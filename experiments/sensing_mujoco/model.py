"""Single-pole DeepMind Control Suite model and its sampled linearization."""

from __future__ import annotations

import hashlib
import importlib.metadata
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STATE_NAMES = ("cart_position", "pole_angle", "cart_velocity", "pole_angular_velocity")
STATE_UNITS = ("m", "rad", "m/s", "rad/s")
FD_STEPS = (1e-3, 3e-4, 1e-4, 3e-5)


def _bytes(value: str | bytes) -> bytes:
    return value.encode("utf-8") if isinstance(value, str) else bytes(value)


def _state(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (4,) or not np.all(np.isfinite(result)):
        raise ValueError("state must be a finite vector of shape (4,)")
    return result


class CartpolePlant:
    """Hold each input for an integer number of native MuJoCo steps."""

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
        if (
            self.physics.model.nq,
            self.physics.model.nv,
            self.physics.model.nu,
            self.physics.model.na,
        ) != (2, 2, 1, 0):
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

    def reset(self, state: np.ndarray) -> None:
        state = _state(state)
        self.physics.reset()
        with self.physics.reset_context():
            self.physics.data.qpos[:] = state[:2]
            self.physics.data.qvel[:] = state[2:]
            self.physics.data.ctrl[:] = 0.0

    def state(self) -> np.ndarray:
        """Read the physical state for logging and linearization."""
        return np.concatenate((self.physics.data.qpos, self.physics.data.qvel))

    def map(self, state: np.ndarray, command: float) -> np.ndarray:
        """One held-input transition from a specified physical state."""
        self.reset(state)
        if not self.control_bounds[0] <= command <= self.control_bounds[1]:
            raise ValueError("Command outside the actuator range")
        self.physics.set_control(np.array([command]))
        self.physics.step(nstep=self.substeps)
        return self.state()

    def source_metadata(self) -> dict:
        """Versions, exact loaded source hashes and compiled physical parameters."""
        model = self.physics.model
        return {
            "source": "DeepMind Control Suite, cartpole/balance, single pole",
            "source_url": "https://github.com/google-deepmind/dm_control",
            "license": "Apache-2.0",
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("dm-control", "mujoco", "numpy", "scipy")
            },
            "xml_sha256": hashlib.sha256(_bytes(self.xml)).hexdigest(),
            "asset_sha256": {
                name: hashlib.sha256(_bytes(value)).hexdigest()
                for name, value in sorted(self.assets.items())
            },
            "cartpole_python_sha256": hashlib.sha256(
                Path(self._cartpole.__file__).read_bytes()
            ).hexdigest(),
            "native_dt": self.native_dt,
            "control_interval": self.control_interval,
            "native_substeps_per_command": self.substeps,
            "integrator_enum": int(model.opt.integrator),
            "gravity": model.opt.gravity.tolist(),
            "pole_length_m": self.pole_length,
            "natural_time_s": self.natural_time,
            "state_scale_diagonal": [
                self.pole_length,
                1.0,
                self.pole_length / self.natural_time,
                1.0 / self.natural_time,
            ],
            "body_mass": model.body_mass.tolist(),
            "body_inertia": model.body_inertia.tolist(),
            "joint_damping": model.dof_damping.tolist(),
            "joint_range": model.jnt_range.tolist(),
            "actuator_gear": model.actuator_gear.tolist(),
            "control_bounds": self.control_bounds.tolist(),
            "state_names": list(STATE_NAMES),
            "state_units": list(STATE_UNITS),
            "adaptations": [
                "deterministic driver initial states instead of suite random reset",
                "held-command observation interval may exceed native dt",
                "suite full-state observation and reward are not controller inputs",
            ],
        }


@dataclass(frozen=True)
class Linearization:
    A: np.ndarray
    b: np.ndarray
    control_interval: float
    diagnostics: dict

    def as_dict(self):
        return {
            "A": self.A.tolist(),
            "b": self.b.tolist(),
            "control_interval": self.control_interval,
            "diagnostics": self.diagnostics,
        }


def _jacobian(plant: CartpolePlant, step: float) -> np.ndarray:
    result = np.empty((4, 5))
    for j in range(5):
        z = np.zeros(5)
        z[j] = step
        result[:, j] = (plant.map(z[:4], z[4]) - plant.map(-z[:4], -z[4])) / (2 * step)
    return result


def linearize(plant: CartpolePlant) -> Linearization:
    """Differentiate the held-input transition at the upright equilibrium."""
    equilibrium = plant.map(np.zeros(4), 0.0)
    if np.linalg.norm(equilibrium, ord=np.inf) > 1e-14:
        raise ValueError("The zero-input upright state is not an equilibrium")
    jacobians = [_jacobian(plant, h) for h in FD_STEPS]
    changes = [
        float(
            np.linalg.norm(current - previous, ord=np.inf)
            / max(1.0, np.linalg.norm(current, ord=np.inf))
        )
        for previous, current in zip(jacobians, jacobians[1:])
    ]
    tolerance = 1e-7
    if not changes[-1] <= tolerance:
        raise ValueError("The two finest central differences do not agree")
    diagnostics = {
        "fd_steps": list(FD_STEPS),
        "fd_relative_changes": changes,
        "fd_convergence_tolerance": tolerance,
    }
    finest = jacobians[-1]
    plant.reset(np.zeros(4))
    return Linearization(
        finest[:, :4].copy(), finest[:, 4].copy(), plant.control_interval, diagnostics
    )
