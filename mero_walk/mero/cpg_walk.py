"""Alternating foot trajectories with IMU feedback for the MERO walking runtime."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .joints import JOINTS, JOINT_RANGE, STAND_POSE

_LEG_JOINTS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
_SIDES = ("right", "left")
# Sagittal link geometry in the MJCF zero pose.
_THIGH = math.hypot(.006, .062)
_SHIN = math.hypot(.008, .062)
_THIGH_ANGLE = math.atan2(.006, .062)
_SHIN_ANGLE = math.atan2(-.008, .062)
_LIMITS = {
    "stride_m": (.020, .075), "lift_m": (.018, .042), "bend_rad": (.25, .70),
    "sway_rad": (.03, .28), "sway_lead_cycles": (-.12, .18), "lean_rad": (-.035, .16),
    "roll_feedback": (.05, .70), "pitch_feedback_m": (0., .32), "ankle_comp": (.5, 1.),
    "foot_trim_m": (-.025, .012), "ankle_balance_pitch": (0., 2.1),
    "ankle_balance_roll": (0., 1.6), "stance_kp_scale": (1.35, 3.25),
}


class CpgWalk:
    gyro_frame = "body"
    order = tuple(joint for joint in JOINTS if joint != "head")
    obs_size = 0
    act_size = len(order)

    def __init__(self, path: str | Path):
        self.path = str(path)
        profile = json.loads(Path(path).read_text(encoding="utf-8"))
        self.hz = float(profile["control_hz"])
        self.cycle_steps = int(profile["cycle_steps"])
        self.ramp_ticks = int(profile.get("ramp_ticks", 10))
        if self.hz != 22.5 or not 24 <= self.cycle_steps <= 48:
            raise ValueError("expected a 22.5 Hz CPG profile with a 24–48 tick cycle")
        if not 4 <= self.ramp_ticks <= 30:
            raise ValueError("expected a 4–30 tick CPG startup ramp")
        self.params = {k: float(profile["params"][k]) for k in _LIMITS}
        for name, (lower, upper) in _LIMITS.items():
            if not lower <= self.params[name] <= upper:
                raise ValueError(f"CPG parameter out of range: {name}")
        gains = profile.get("position_gains", {})
        self.stand_kp = int(gains.get("stand", 425))
        self.swing_kp = int(gains.get("swing", 125))
        self.swing_knee_kp = int(gains.get("swing_knee", 175))
        self.stance_kp_max = int(gains.get("stance_max", 750))
        if not (1 <= self.swing_kp <= self.stance_kp_max <= 750
                and 1 <= self.swing_knee_kp <= self.stance_kp_max and 1 <= self.stand_kp <= 750):
            raise ValueError("CPG position gains exceed the supported 1–750 range")
        self.meta = {"control_hz": self.hz, "cycle_steps": self.cycle_steps,
                     "ramp_ticks": self.ramp_ticks, "params": self.params,
                     "position_gains": {"stand": self.stand_kp, "swing": self.swing_kp,
                                        "swing_knee": self.swing_knee_kp, "stance_max": self.stance_kp_max}}
        self.stand_pose = {**STAND_POSE, **self._targets(0., 0., 0., self.params["lean_rad"], 0., 0.)}
        self.reset()

    def reset(self) -> None:
        self.phase_step = 0
        self.last_phase_step = 0
        self.motion_ticks = 0
        self.swing_side = None
        self.last_action = np.zeros(self.act_size, dtype=np.float32)

    def configure_control(self, control: dict) -> None:
        control.update(hz=self.hz, kp_stand=self.stand_kp, kp_walk=self.swing_kp, walk_ramp_s=0.,
                       kp_walk_joints={"left_knee": self.swing_knee_kp, "right_knee": self.swing_knee_kp})

    def step(self, gyro, proj_grav, q, dq, cmd) -> dict[str, float]:
        self.motion_ticks = min(self.ramp_ticks, self.motion_ticks + 1) if cmd[0] > .015 else max(0, self.motion_ticks - 1)
        if not self.motion_ticks:
            self.phase_step = 0
        self.last_phase_step = self.phase_step
        phase = self.last_phase_step / self.cycle_steps
        self.swing_side = next((side for i, side in enumerate(_SIDES)
                                if self.motion_ticks >= 5 and .10 < (phase + .5 * i) % 1. < .38), None)
        leg_targets = self._tilt_targets(phase, self.motion_ticks / self.ramp_ticks, gyro, proj_grav)
        if self.motion_ticks:
            self.phase_step = (self.phase_step + 1) % self.cycle_steps
        targets = {n: leg_targets.get(n, self.stand_pose[n]) for n in self.order}
        self.last_action = np.array(list(targets.values()), dtype=np.float32)
        return targets

    def balance(self, gyro, proj_grav) -> dict[str, float]:
        return {**self.stand_pose, **self._tilt_targets(0., 0., gyro, proj_grav)}

    def _tilt_targets(self, phase, amount, gyro, proj_grav) -> dict[str, float]:
        roll = math.atan2(-float(proj_grav[1]), -float(proj_grav[2]))
        pitch = math.asin(float(np.clip(proj_grav[0], -1., 1.)))
        return self._targets(phase, amount, roll, pitch, *gyro[:2])

    def gains(self, walk_kp: dict[str, int]) -> dict[str, int]:
        gains = {}
        for side in _SIDES:
            scale = 1. if side == self.swing_side else self.params["stance_kp_scale"]
            for name in _LEG_JOINTS:
                joint = f"{side}_{name}"
                gains[joint] = min(self.stance_kp_max, round(walk_kp[joint] * scale))
        return gains

    def _targets(self, phase, amount, roll, pitch, wx, wy) -> dict[str, float]:
        p = self.params
        feet_phase = (phase + np.array([0., .5])) % 1.
        swing = ((feet_phase - .06) % 1.) / .36
        s = np.minimum(swing, 1.)
        stride = np.where(swing < 1., s**3 * (10 + s * (-15 + 6*s)) - .5,
                          .5 - ((feet_phase - .42) % 1.) / .64)
        pitch_error = np.clip(pitch - p["lean_rad"] + .04 * wy, -.25, .25)
        x = p["foot_trim_m"] + amount * p["stride_m"] * stride + p["pitch_feedback_m"] * pitch_error
        depth = math.sqrt(_THIGH**2 + _SHIN**2 + 2 * _THIGH * _SHIN * math.cos(p["bend_rad"]))
        depth -= amount * p["lift_m"] * np.sin(math.pi * s)**2
        bend = np.arccos(np.clip((x*x + depth*depth - _THIGH**2 - _SHIN**2) / (2 * _THIGH * _SHIN), -.98, .999))
        hip_pitch = _THIGH_ANGLE - np.arctan2(x, depth) - np.arctan2(_SHIN * np.sin(bend), _THIGH + _SHIN * np.cos(bend))
        knee = bend + _SHIN_ANGLE - _THIGH_ANGLE
        ankle_pitch = -hip_pitch - knee - p["ankle_comp"] * pitch + p["ankle_balance_pitch"] * pitch_error
        hip_roll = -amount * p["sway_rad"] * math.sin(math.tau * (phase + p["sway_lead_cycles"]))
        hip_roll -= p["roll_feedback"] * (roll + .045 * wx)
        ankle_roll = -hip_roll - p["ankle_comp"] * roll
        ankle_roll += p["ankle_balance_roll"] * np.clip(roll + .05 * wx, -.20, .20)
        targets = {}
        for i, side in enumerate(_SIDES):
            angles = (0., hip_roll, hip_pitch[i], knee[i], ankle_pitch[i], ankle_roll)
            for name, angle in zip(_LEG_JOINTS, angles, strict=True):
                joint = f"{side}_{name}"
                targets[joint] = float(np.clip(angle, *JOINT_RANGE[joint]))
        return targets
