"""Straight-line reference with at most one velocity change, shared by the training env (init_trirotor_env.py)
and src/simulateC.py so both fly the same reference. Pure numpy: importable without gym or stable-baselines3.

Times are seconds since release (negative during the warm-up, which flies the first segment).
"""
import numpy as np


class StraightReference:
    """Straight line from pos0 at vel0. With a switch, a new straight line from the planned switch point
    pos0 + vel0 * t_switch at vel1 (not from wherever the vehicle is then, so every flight of the same
    reference is compared against the same line)."""

    def __init__(self, pos0, vel0, t_switch=None, vel1=None):
        self.pos0 = np.asarray(pos0, dtype=float)
        self.vel0 = np.asarray(vel0, dtype=float)
        self.t_switch = None if t_switch is None else float(t_switch)
        self.vel1 = None if vel1 is None else np.asarray(vel1, dtype=float)
        if (self.t_switch is None) != (self.vel1 is None):
            raise ValueError("give both t_switch and vel1, or neither")
        if np.linalg.norm(self.vel0) == 0 or (self.vel1 is not None and np.linalg.norm(self.vel1) == 0):
            raise ValueError("reference velocities must be non-zero")

    def segment(self, t):
        """(start point, start time, velocity) of the segment active at t."""
        if self.t_switch is None or t < self.t_switch:
            return self.pos0, 0.0, self.vel0
        return self.pos0 + self.vel0 * self.t_switch, self.t_switch, self.vel1

    def position(self, t):
        """Where the vehicle would be if it flew the reference exactly."""
        start, t_start, vel = self.segment(t)
        return start + vel * (t - t_start)

    def closest(self, pos, t):
        """(desired position, desired velocity): the point on the active line closest to pos, moving at the
        segment velocity. No along-track error, only cross-track and height error: the zero-curvature case of
        GeneralCode's LoiterTrajectory::GetReference."""
        start, _, vel = self.segment(t)
        direction = vel / np.linalg.norm(vel)
        return start + np.dot(np.asarray(pos, dtype=float) - start, direction) * direction, vel

    def path_error(self, pos, t):
        """(horizontal cross-track, vertical) components of pos minus the closest point on the active line.
        Cross-track is positive to the left of the horizontal track (+y for a +x track)."""
        des_pos, vel = self.closest(pos, t)
        error = np.asarray(pos, dtype=float) - des_pos
        horizontal = np.array([vel[0], vel[1]])
        norm = np.linalg.norm(horizontal)
        if norm < 1e-9:  # vertical line: no horizontal track direction, report the y error
            return float(error[1]), float(error[2])
        left = np.array([-horizontal[1], horizontal[0]]) / norm
        return float(np.dot(error[:2], left)), float(error[2])
