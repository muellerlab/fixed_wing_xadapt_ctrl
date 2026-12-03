"""learning environment for the fixed-wing controller using trirotor_sim's GeneralCode bindings

Vehicle 130, the Strix Stratosurfer: one fixed pusher prop, two ailerons, conventional tail (elevator, rudder),
flown by GeneralCode's trirotor logic with singlePusherMotor (GC.Strix, Strix_T). The policy replaces the
onboard rate controller and mixer.

example:
  offboard guidance (100 Hz; simulation.guidance:   -> desired attitude and thrust
    tecs, solver, or solver_indi = solver + INDI)
  PX4 attitude controller                           -> commanded body rates
  policy                                            -> trirotor manual cmd (pusher thrust, surface angles)

  where
PX4 rate controller + mixer -> expert action in the same 5 outputs, used for behaviour cloning
Actions, in [-1, 1]: [pusher, aileron R, aileron L, elevator, rudder].

observation_space.command_mode chooses what the policy is commanded with (see state_vector):
  rates (default)  the policy sees the PX4 attitude controller's commanded body rates and is rewarded for rate
                   tracking: it replaces the rate controller and mixer
  attitude         the policy sees the offboard attitude setpoint and the measured attitude and is rewarded for
                   attitude tracking: it replaces the attitude controller, rate controller and mixer
  acceleration     the policy sees the position controller's commanded proper acceleration and the measured one
                   (world frame, z up, gravity included: GeneralCode's cmd_proper_acc, after the solver's
                   saturation and bank limits) and is rewarded for acceleration tracking: it replaces the flight
                   condition solver (and its INDI correction), attitude controller, rate controller and mixer.
                   Needs guidance solver or solver_indi.
The expert is the same chain in every mode (guidance -> PX4 attitude -> rate -> mixer).

Privileged parameters e (the teacher's env encoder input):
  randomization.aero configs  raw values, z-scored only by the running observation mean/std: the sampled
                              PARAMETER_NAMES values, the episode's aero bank row (the bank's varying coefficients,
                              learning/env/aero_bank.py), then the steady wind [m/s] if wind.privileged. The row is
                              given to the simulator and to the guidance model (with the sampled mass and prop
                              constant), and its trim airspeed is the episode's trim speed.
  older configs               fractional deviations of PARAMETER_NAMES from nominal, then wind / max_speed.
"""

import atexit
import collections
import contextlib
import ctypes
import math
import os
import sys

import numpy as np
from gym import spaces
from ruamel.yaml import YAML
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import VecEnv

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_DIR, "trirotor_sim", "build"))
import GeneralCode as GC  # noqa: E402
from learning.env.reference import StraightReference  # noqa: E402
from learning.env.aero_bank import AeroBank  # noqa: E402

VEHICLE_ID = 130  # Strix Stratosurfer (QC_TYPE_STRATOSURFER)
TRIM_SPEED = 15.0  # [m/s]
START_ALTITUDE = 100.0  # [m] high enough that a descending reference never nears the 2 m crash floor
GRAVITY = 9.81
COMMAND_FLAGS = GC.FLAG_DISABLE_ONBOARD_STATE_SAFETY_CHECKS

PARAMETER_NAMES = ("mass", "inertia_xx", "inertia_yy", "inertia_zz", "propellerThrustFromSpeedSqr",
                   "propellerTorqueFromThrust", "motorTimeConst") #intrinsic parameters fed to the latent encoder***

VEL_TRIM = np.array([TRIM_SPEED, 0.0, 0.0])  # default trim ground velocity (episodes use vel_trim: the aero row's)
POS_START = np.array([0.0, 0.0, START_ALTITUDE])
WIND = np.zeros(3)  # what the offboard guidance is told: it does not know the simulated wind
TURBULENCE_INTENSITIES = {"light": GC.TurbulenceIntensity.LIGHT, "moderate": GC.TurbulenceIntensity.MODERATE,
                          "severe": GC.TurbulenceIntensity.SEVERE}
TURBULENCE_BURN_IN_DT = 0.01  # [s] step for running the gust filters to steady state before release
WIND_SIZE = 3
ACC_ZERO = np.zeros(3)
PROPER_ACC_LEVEL = np.array([0.0, 0.0, GRAVITY])
ACTION_SIZE = 5  # pusher, aileron R, aileron L, elevator, rudder
ENV_DIR = os.path.dirname(os.path.abspath(__file__))


def load_aero_bank(cfg):
    """The aero bank of randomization.aero, or None for configs without that section (old e layout)."""
    aero = cfg["randomization"].get("aero")
    if aero is None:
        return None
    return AeroBank(os.path.join(ENV_DIR, aero.get("bank", "aero_banks/strix.npz")))


def env_param_size(cfg, bank):
    """Size of e: the physical parameters, the bank's varying aero coefficients (randomization.aero configs),
    then the steady wind if the teacher gets it."""
    privileged_wind = cfg.get("wind", {}).get("privileged", False)
    return len(PARAMETER_NAMES) + (len(bank.varying) if bank is not None else 0) + (WIND_SIZE if privileged_wind else 0)


# GeneralCode's WgsConversions printf()s from its constructor and destructor, once per vehicle built or freed.
_LIBC = ctypes.CDLL(None)
_DEVNULL = os.open(os.devnull, os.O_WRONLY)


@contextlib.contextmanager
def _silence_c_stdout():
    """Drop anything C++ prints to stdout inside this block."""
    sys.stdout.flush()
    _LIBC.fflush(None)
    saved = os.dup(1)
    os.dup2(_DEVNULL, 1)
    try:
        yield
    finally:
        _LIBC.fflush(None)
        os.dup2(saved, 1)
        os.close(saved)


def _silence_stdout_at_exit():
    """The last vehicles are freed during interpreter shutdown, after all program output."""
    sys.stdout.flush()
    _LIBC.fflush(None)
    os.dup2(_DEVNULL, 1)


atexit.register(_silence_stdout_at_exit)


def quat_from_ypr(yaw, pitch, roll):
    """(yaw, pitch, roll) -> quaternion (w, x, y, z), GeneralCode's FromEulerYPR convention."""
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def ypr_from_quat(q):
    w, x, y, z = q
    return (math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
            math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
            math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))


def quat_conj(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z])


def quat_mul(a, b):
    """Hamilton product a ⊗ b of (w, x, y, z) quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def canonical_quat(q):
    """q and -q are the same rotation: return the one with w >= 0."""
    q = np.asarray(q, dtype=float)
    return -q if q[0] < 0 else q


def attitude_error(att, cmd_att):
    """Body-frame rotation vector [rad] from the attitude att to the commanded cmd_att, i.e. of
    conj(att) ⊗ cmd_att, along the shorter way round: (roll, pitch, yaw) error for small angles."""
    q = canonical_quat(quat_mul(quat_conj(att), cmd_att))
    v = q[1:]
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.zeros(3)
    return 2.0 * math.atan2(s, q[0]) / s * v


COMMAND_MODES = ("rates", "attitude", "acceleration")
# simulation.guidance: where the offboard attitude setpoint + thrust comes from
#   tecs         TECS energy loops + lateral guidance (run_tecs_attitude_setpoint)
#   solver       position control + flight condition solver (run_attitude_setpoint), plain NDI
#   solver_indi  as solver, with the solver's INDI residual correction set up and fed as the lab's
#                TrirotorLoiterFlightControl node does (filter at the offboard rate, prop model from the vehicle
#                constants, telemetry accelerometer / KF state / thrust from ESC RPM each offboard tick)
GUIDANCE_MODES = ("tecs", "solver", "solver_indi")
STATE_SIZES = {"rates": 10, "attitude": 15, "acceleration": 15}


def state_vector(mode, ang_vel, proper_acc_x, cmd_ang_vel, cmd_att, att, cmd_thrust, airspeed, alpha,
                 proper_acc=None, cmd_proper_acc=None):
    """The policy's state x_t (shared with src/simulateC.py, so both build it the same way).
      rates         gyro(3), proper_acc_x, commanded body rates(3), cmd_thrust, airspeed, alpha             (10)
      attitude      gyro(3), proper_acc_x, commanded attitude(4), measured attitude(4), cmd_thrust, airspeed,
                    alpha (15)
      acceleration  gyro(3), measured proper acceleration(3), commanded proper acceleration(3), measured
                    attitude(4), airspeed, alpha (15); accelerations world frame, z up, gravity included [m/s^2]
    Quaternions (w, x, y, z) with w >= 0."""
    if mode == "acceleration":
        return np.concatenate((ang_vel, proper_acc, cmd_proper_acc, canonical_quat(att), [airspeed, alpha]))
    if mode == "attitude":
        return np.concatenate((ang_vel, [proper_acc_x], canonical_quat(cmd_att), canonical_quat(att),
                               [cmd_thrust, airspeed, alpha]))
    return np.concatenate((ang_vel, [proper_acc_x], cmd_ang_vel, [cmd_thrust, airspeed, alpha]))


def actuator_message(nominal, action):
    """Policy action [pusher, aileron R, aileron L, elevator, rudder] in [-1, 1] -> trirotor manual command, as
    GeneralCode drives the Strix: pusher thrust in [0, maxThrustPerPropeller] N, which the onboard mixer turns into
    prop speed with the vehicle's prop model (so the prop and motorMaxSpeed limit it, as in the sim), and surface
    angles from the PX4-style normalized deflections through the vehicle's servo calibration."""
    thrust = 0.5 * (float(action[0]) + 1.0) * float(nominal.maxThrustPerPropeller)
    aileron, tail = nominal.surface_angles_from_normalized([float(action[1]), float(action[2])],
                                                           [float(action[3]), float(action[4])])
    return GC.make_trimotor_manual_command(COMMAND_FLAGS, [thrust, 0.0], aileron, tail)


def rotate_to_body(q, v):
    """Inertial vector -> body frame."""
    w, x, y, z = q
    tx, ty, tz = 2 * (-y * v[2] + z * v[1]), 2 * (-z * v[0] + x * v[2]), 2 * (-x * v[1] + y * v[0])
    return np.array([v[0] + w * tx - y * tz + z * ty,
                     v[1] + w * ty - z * tx + x * tz,
                     v[2] + w * tz - x * ty + y * tx])


def rotate_to_world(q, v):
    """Body vector -> inertial frame (inverse of rotate_to_body)."""
    w, x, y, z = q
    return rotate_to_body((w, -x, -y, -z), v)


class _Vehicle:
    """One simulated vehicle with its offboard guidance and expert."""

    def __init__(self, cfg, nominal, mixer, att_ctrl, rng, history_len=0, bank=None):
        sim = cfg["simulation"]
        # randomization.aero configs (bank given): raw e with the aero coefficients, and the guidance is built from
        # the episode's sampled vehicle; older configs: fraction e, guidance from the nominal vehicle
        self.bank = bank
        self.aero_enabled = bank is not None and bool(cfg["randomization"]["aero"].get("enabled", True))
        self.history_len = history_len  # 0: no history (Phase 1)
        self.command_mode = cfg["observation_space"].get("command_mode", "rates")  # older configs: rates
        self.dt = float(sim["sim_dt"])
        self.dt_us = int(round(self.dt * 1e6))
        self.max_steps = int(round(float(sim["max_t"]) / self.dt))
        self.warmup_steps = int(round(float(sim["warmup_t"]) / self.dt))
        self.offboard_steps = int(round(float(sim["offboard_dt"]) / self.dt))
        self.offboard_delay = int(round(float(sim["offboard_latency"]) / self.dt))
        self.guidance_mode = sim.get("guidance", "tecs")  # older configs: tecs
        self.indi_time_const = float(sim.get("indi_time_const", 0.5))  # [s] the lab's value
        self.com_delay = int(round(float(sim["com_latency"]) / self.dt))
        self.rand = cfg["randomization"]
        self.rew = cfg["rewards"]
        # older configs have no wind/turbulence sections: both off
        self.wind_cfg = cfg.get("wind", {"enabled": False, "privileged": False})
        self.turb_cfg = cfg.get("turbulence", {"enabled": False})
        self.turb_burn_in_t = float(self.turb_cfg.get("burn_in_t", 20.0))
        # older configs have no velocity_change section: one straight line
        self.vel_change_cfg = cfg.get("velocity_change", {"enabled": False})
        self.nominal = nominal
        self.mixer = mixer
        self.att_ctrl = att_ctrl
        self.rng = rng
        self.max_motor_thrust = float(nominal.maxThrustPerPropeller)
        self.max_roll = float(nominal.stabilizeMaxRoll)
        self.max_pitch = float(nominal.stabilizeMaxPitch)
        self.aero_offset = np.array([nominal.aeroRefPointToComOffset_x, nominal.aeroRefPointToComOffset_y,
                                     nominal.aeroRefPointToComOffset_z])
        self.nominal_model = self._aero_model(nominal, nominal.aeroCoeffs)
        if bank is not None:
            self.nominal_aero_e = bank.varying_values(nominal.simAeroCoeffs)  # e's aero part with aero disabled
        self.reset()

    def _aero_model(self, c, coeffs):
        return GC.LinearAerodynamicModel(c.mass, GC.AIR_DENSITY, c.wingParams, coeffs, self.aero_offset)

    def _sample_constants(self):
        c = self.nominal.copy()
        fractions = np.zeros(len(PARAMETER_NAMES))
        if self.rand["enabled"]:
            for i, name in enumerate(PARAMETER_NAMES):
                limit = float(self.rand[name])
                fractions[i] = self.rng.uniform(-limit, limit)
                setattr(c, name, getattr(self.nominal, name) * (1.0 + fractions[i]))
        # aero: one bank row for the whole vehicle, in the sim's coefficients and the controllers' alike (no model
        # mismatch); the row's trim airspeed is this episode's trim speed
        self.trim_speed, self.bank_row = TRIM_SPEED, None
        if self.aero_enabled:
            self.bank_row = int(self.rng.integers(len(self.bank)))
            self.bank.apply_row(c.simAeroCoeffs, self.bank_row)
            self.bank.apply_row(c.aeroCoeffs, self.bank_row)
            self.trim_speed = self.bank.airspeed(self.bank_row)
            self.aero_e = self.bank.aero[self.bank_row, self.bank.varying]
        elif self.bank is not None:
            self.aero_e = self.nominal_aero_e
        return c, fractions

    def _sample_wind(self):
        """Steady world-frame wind for this episode: uniform direction, magnitude uniform in [0, max_speed]."""
        if not self.wind_cfg["enabled"]:
            return np.zeros(WIND_SIZE)
        heading = self.rng.uniform(0.0, 2.0 * math.pi)
        speed = self.rng.uniform(0.0, float(self.wind_cfg["max_speed"]))
        vertical = float(self.wind_cfg.get("max_vertical", 0.0))
        return np.array([speed * math.cos(heading), speed * math.sin(heading),
                         self.rng.uniform(-vertical, vertical) if vertical > 0 else 0.0])

    def _make_turbulence(self, wingspan, airspeed):
        """Dryden gusts with their own seed from the env RNG, run to steady state (the filters start at
        zero and the longitudinal time constant is several seconds at this altitude)."""
        if not self.turb_cfg["enabled"]:
            return None
        names = list(self.turb_cfg["intensities"])
        intensity = TURBULENCE_INTENSITIES[names[int(self.rng.integers(len(names)))]]
        turbulence = GC.DrydenTurbulenceModel(wingspan, START_ALTITUDE, airspeed, intensity)
        turbulence.seed(int(self.rng.integers(0, 2 ** 31 - 1)))
        for _ in range(int(round(self.turb_burn_in_t / TURBULENCE_BURN_IN_DT))):
            turbulence.simulate(TURBULENCE_BURN_IN_DT)
        return turbulence

    def _make_vehicle(self, c):
        """Strix sim from the sampled constants. Strix_T rebuilds its servo calibrations and dynamics from the
        vehicle type, so only what is passed here (mass, inertia, prop, aero model) is randomized."""
        timer = GC.ManualTimer()
        tri = GC.Strix(
            timer, c.mass, np.array([c.inertia_xx, c.inertia_yy, c.inertia_zz]),
            motor_position=np.array([-c.dy2, 0.0, c.dz]),  # QuadcopterConstants: dy2 behind the CG, dz above it
            motor_min_speed=0.0, motor_max_speed=c.motorMaxSpeed,
            prop_thrust_from_speed_sqr=c.propellerThrustFromSpeedSqr,
            prop_torque_from_speed_sqr=c.propellerTorqueFromThrust * c.propellerThrustFromSpeedSqr,
            motor_time_const=c.motorTimeConst, motor_inertia=c.motorInertia,
            aero_model=self._aero_model(c, c.simAeroCoeffs), vehicle_id=VEHICLE_ID,
            onboard_logic_period=self.dt)
        return timer, tri

    def _make_guidance(self, c):
        """Offboard guidance. randomization.aero configs: its aero model and prop model are the episode's sampled
        vehicle c (aero coefficients, mass, prop constant), so the expert has the correct model; older configs:
        the nominal vehicle. Gains are the vehicle constants either way."""
        if self.bank is None:
            c, model = self.nominal, self.nominal_model
        else:
            model = self._aero_model(c, c.aeroCoeffs)
        fw, tc, lg = c.fixedWingControlConsts, c.tecsControlConsts, c.lateralGuidanceConsts
        ctrl = GC.TrirotorFixedWingController(model)
        ctrl.set_parameters(fw.posControl_natFreq_x, fw.posControl_natFreq_y, fw.posControl_natFreq_z,
                            fw.posControl_damping_x, fw.posControl_damping_y, fw.posControl_damping_z,
                            fw.attControl_timeConst_x, fw.attControl_timeConst_y, fw.attControl_timeConst_z,
                            fw.attControl_integralGain, fw.attControl_integralLimit_x,
                            fw.attControl_integralLimit_y, fw.attControl_integralLimit_z)
        ctrl.set_lateral_guidance_parameters(lg.maxBankAngle, lg.minHeadingSpeed)
        ctrl.set_tecs_parameters(tc.throttle_Kp, tc.throttle_Ki, tc.pitch_Kp, tc.pitch_Ki,
                                 tc.energyDistributionWeight, tc.heightRateTimeConst,
                                 tc.maxClimbRateDemand, tc.minClimbRateDemand, tc.maxAirspeedDemandRate,
                                 tc.minPitchAngle, tc.maxPitchAngle, tc.minThrust, tc.maxThrust,
                                 tc.throttleTrim, tc.pitchTrim, tc.throttleIntegratorLimit,
                                 tc.pitchIntegratorLimit, tc.loadFactorCompensationGain)
        if self.guidance_mode == "solver_indi":
            # as the lab's TrirotorLoiterFlightControl node: filter at the offboard rate, prop model from the
            # vehicle constants (without set_indi_filter the correction stays zero: plain solver)
            ctrl.set_indi_filter(self.offboard_steps * self.dt, self.indi_time_const)
            ctrl.set_propeller_model(c.propellerThrustFromSpeedSqr, c.propellerDiameter,
                                     c.propAirspeedModel.thrustFalloff1, c.propAirspeedModel.thrustFalloff2)
        return ctrl

    def _sample_reference(self):
        """The trim line from POS_START at the episode's trim speed V, then (velocity_change) one switch at a
        uniform time to [V, vy, vz] with vy, vz uniform in +/- lateral_max, vertical_max [m/s]."""
        vc = self.vel_change_cfg
        if not vc["enabled"]:
            return StraightReference(POS_START, self.vel_trim)
        t_switch = self.rng.uniform(*[float(t) for t in vc["switch_t"]])
        lateral, vertical = float(vc["lateral_max"]), float(vc["vertical_max"])
        vel1 = np.array([self.trim_speed, self.rng.uniform(-lateral, lateral), self.rng.uniform(-vertical, vertical)])
        return StraightReference(POS_START, self.vel_trim, t_switch, vel1)

    def _trim_position(self, t_rel):
        return self.reference.position(t_rel)

    def _set_state(self, pos, att):
        tri = self.tri
        tri.set_position(pos)
        tri.set_velocity(self.vel_trim)
        tri.set_attitude(att)
        tri.set_angular_velocity(np.zeros(3))
        tri.set_kf_position(pos)
        tri.set_kf_velocity(self.vel_trim)
        tri.set_kf_attitude(att)
        tri.set_kf_angular_velocity(np.zeros(3))

    def reset(self, ypr_offset=None):
        """Start at the trim of the sampled vehicle (15 m/s, or the sampled aero row's trim airspeed), held while
        the actuators settle, then released with a perturbed attitude (as src/simulateC.py). With
        velocity_change, the reference switches once to a new random line during the episode."""
        c, fractions = self._sample_constants()
        self.vel_trim = np.array([self.trim_speed, 0.0, 0.0])  # ground velocity tracked until the switch
        self.wind = self._sample_wind()  # steady, world frame
        self.reference = self._sample_reference()
        self.wind_total = self.wind.copy()  # steady + gust, what the sim is given
        privileged_wind = self.wind_cfg.get("privileged", False)
        if self.bank is not None:
            # e raw, normalized only by the env's running mean/std (as the original xadapt): the sampled
            # physical parameters, the aero row's varying coefficients, then the steady wind [m/s]
            parts = [np.array([float(getattr(c, name)) for name in PARAMETER_NAMES]), self.aero_e]
            if privileged_wind:
                parts.append(self.wind)
            self.parameters = np.concatenate(parts)
        elif privileged_wind:
            # older configs: fractional deviations from nominal, then wind / max_speed
            scale = float(self.wind_cfg.get("max_speed", 0.0)) or 1.0
            self.parameters = np.concatenate((fractions, self.wind / scale))
        else:
            self.parameters = fractions
        with _silence_c_stdout():
            self.timer, self.tri = self._make_vehicle(c)
        air_vel_trim = self.vel_trim - self.wind  # same ground velocity in any wind: trim for the air velocity
        self.turbulence = self._make_turbulence(float(c.wingParams.b), float(np.linalg.norm(air_vel_trim)))
        trim = GC.CoordinatedFlightConditionSolver(self._aero_model(c, c.simAeroCoeffs)).solve(air_vel_trim, PROPER_ACC_LEVEL)
        self.att_trim = trim.att
        if ypr_offset is None:
            ypr_offset = np.radians(self.rng.uniform(-10.0, 10.0, 3))
        ypr = np.array(ypr_from_quat(self.att_trim)) + ypr_offset
        self.att_init = quat_from_ypr(*ypr)

        self.guidance = self._make_guidance(c)  # new each episode: TECS integrators and the INDI filter start at zero
        self.last_good_setpoint = (self.att_trim, float(trim.T))  # held if the solver goes degenerate
        self.rate_ctrl = GC.PX4FixedWingAngularVelocityController()
        self.offboard_queue = collections.deque()
        self.action_queue = collections.deque()
        self.cmd_att = self._limit_attitude(self.att_trim)
        self.cmd_thrust = float(trim.T)
        self.cmd_proper_acc = PROPER_ACC_LEVEL.copy()  # trim: level, unaccelerated
        self.last_action = np.zeros(ACTION_SIZE)
        self.step_index = -self.warmup_steps
        self.offboard_count = 0
        self.ep_return = 0.0
        self.ep_length = 0
        self.ep_rate_sq_error = 0.0
        self.ep_att_sq_error = 0.0
        self.ep_acc_sq_error = 0.0
        self.ep_path_abs = np.zeros(2)  # ∫|e| dt of (cross-track, vertical) from the active reference line
        self.ep_path_sq = np.zeros(2)

        self._set_state(self._trim_position(self.step_index * self.dt), self.att_trim)
        self.prev_vel = self.vel_trim.copy()
        self._read_state()
        self._compute_expert()
        self.history = collections.deque(maxlen=max(self.history_len, 1))
        while self.step_index < 0:
            self._push_history()
            self._advance(self.expert_action)
            self.last_action = self.expert_action.copy()
        self.last_action = self.expert_action.copy()

    def _limit_attitude(self, att):
        yaw, pitch, roll = ypr_from_quat(att)
        return quat_from_ypr(yaw, max(-self.max_pitch, min(self.max_pitch, pitch)),
                             max(-self.max_roll, min(self.max_roll, roll)))

    def _read_state(self):
        tri = self.tri
        self.pos, self.vel, self.att, self.ang_vel = tri.position(), tri.velocity(), tri.attitude(), tri.angular_velocity()
        # true airspeed, gusts included, as a pitot would see it; ground velocity is self.vel
        self.airspeed_b = rotate_to_body(self.att, self.vel - self.wind_total)
        self.airspeed = float(np.linalg.norm(self.airspeed_b))
        self.steady_airspeed = float(np.linalg.norm(self.vel - self.wind))
        self.alpha = math.atan2(-self.airspeed_b[2], self.airspeed_b[0])
        acc = (self.vel - self.prev_vel) / self.dt
        self.prev_vel = self.vel
        self.proper_acc = acc + PROPER_ACC_LEVEL  # world frame, z up, as GeneralCode's cmd_proper_acc
        self.proper_acc_x = float(rotate_to_body(self.att, self.proper_acc)[0])

    def _compute_expert(self):
        """Commanded body rates and the PX4 expert's action for the current state."""
        self.cmd_ang_vel = self.att_ctrl.desired_angular_velocity(self.cmd_att, self.att, self.airspeed, 0.0)
        torque = self.rate_ctrl.desired_normalized_torques(self.cmd_ang_vel, self.ang_vel, self.airspeed, self.dt)
        thrust = max(min(self.cmd_thrust, self.max_motor_thrust), 0.0)  # all on the pusher
        aileron_cmds, tail_cmds = self.mixer.px4_control_surface_cmds(torque)
        aileron, tail = self.nominal.surface_normalized_from_cmds(aileron_cmds, tail_cmds)
        self.expert_action = np.clip([2.0 * thrust / self.max_motor_thrust - 1.0,
                                      aileron[0], aileron[1], tail[0], tail[1]], -1.0, 1.0)

    def _command_message(self, action):
        return actuator_message(self.nominal, action)

    def _apply_action(self, action):
        message = self._command_message(action)
        if self.com_delay == 0:
            self.tri.set_command_radio_msg(message)
            return
        self.action_queue.append(message)
        if len(self.action_queue) > self.com_delay:
            self.tri.set_command_radio_msg(self.action_queue.popleft())

    def _run_offboard(self):
        self.offboard_count += 1
        if self.offboard_count >= self.offboard_steps:
            self.offboard_count = 0
            self.tri.set_kf_position(self.pos)
            self.tri.set_kf_velocity(self.vel)
            self.tri.set_kf_attitude(self.att)
            # closest point on the active reference line: no along-track error, as LoiterTrajectory
            des_pos, des_vel = self.reference.closest(self.pos, self.step_index * self.dt)
            if self.guidance_mode == "tecs":
                att, thrust = self.guidance.run_tecs_attitude_setpoint(
                    self.pos, self.vel, self.att, des_pos, des_vel, ACC_ZERO, WIND, self.offboard_steps * self.dt)
                proper_acc = PROPER_ACC_LEVEL  # TECS does not go through SolveFlightCondition: no acceleration
            else:
                att, thrust = self._run_solver(des_pos, des_vel)
                # the position controller's proper acceleration after the solver's saturation and bank limits,
                # world frame (GeneralCode's _cmdProperAcc): set before the solve, so valid even when degenerate,
                # and the same with or without the INDI correction
                proper_acc = np.array(self.guidance.cmd_proper_acc(), dtype=float)
            # the policy's acceleration command shares the expert setpoint's latency
            self.offboard_queue.append((self.step_index + self.offboard_delay, att, float(thrust), proper_acc))
        while self.offboard_queue and self.offboard_queue[0][0] <= self.step_index:
            _, att, self.cmd_thrust, self.cmd_proper_acc = self.offboard_queue.popleft()
            self.cmd_att = self._limit_attitude(att)

    def _run_solver(self, des_pos, des_vel):
        """Flight condition solver setpoint (solver / solver_indi), the lab node's sequence: for solver_indi first
        the INDI update from telemetry (thrust from ESC RPM, onboard low-passed accelerometer, KF velocity and
        attitude); a degenerate solve holds the last good setpoint, a best effort (no bracket) is flown."""
        if self.guidance_mode == "solver_indi":
            tel = self.tri.telemetry()
            thrust0 = self.guidance.propeller_thrust(tel["omega"], tel["velocity"], tel["attitude"], WIND)
            self.guidance.update_indi_correction(tel["accel"], tel["velocity"], tel["attitude"], WIND, thrust0)
        # SolveFlightCondition printf()s "Saturating max acceleration!" whenever it clips the commanded
        # acceleration (60 m/s^2), thousands of times per run: dropped here, it is the only thing this call prints
        with _silence_c_stdout():
            att, thrust, status = self.guidance.run_attitude_setpoint(self.pos, self.vel, des_pos, des_vel,
                                                                      ACC_ZERO, WIND)
        if status == GC.SolveStatus.DEGENERATE:
            return self.last_good_setpoint
        self.last_good_setpoint = (att, float(thrust))
        return self.last_good_setpoint

    def _update_wind(self):
        """Steady wind plus this step's gust, given to the sim as one world-frame wind vector. Gusts are in
        the Dryden convention; Trirotor_T::Run maps them to the body frame as (x, -y, -z) and subtracts
        them from the body airspeed, so adding the rotated gust to the wind gives the same airspeed."""
        if self.turbulence is not None:
            self.turbulence.simulate(self.dt)
            g = self.turbulence.linear_velocity()
            self.wind_total = self.wind + rotate_to_world(self.att, np.array([g[0], -g[1], -g[2]]))
        if self.turbulence is not None or self.wind_cfg["enabled"]:
            self.tri.set_wind(self.wind_total)

    def _advance(self, action):
        self._apply_action(action)
        self._update_wind()
        self.tri.run()
        self.timer.advance_us(self.dt_us)
        self.step_index += 1
        if self.step_index < 0:
            self._set_state(self._trim_position(self.step_index * self.dt), self.att_trim)
        elif self.step_index == 0:
            self._set_state(self._trim_position(0.0), self.att_init)
            self.prev_vel = self.vel_trim.copy()
        self._read_state()
        self._run_offboard()
        self._compute_expert()

    def _crashed(self):
        _, pitch, roll = ypr_from_quat(self.att)
        # steady-wind airspeed: a single gust spike does not end the episode (the aero model has no stall)
        return (abs(roll) > math.radians(70.0) or abs(pitch) > math.radians(50.0)
                or not 8.0 < self.steady_airspeed < 30.0 or self.pos[2] < 2.0
                or float(np.linalg.norm(self.ang_vel)) > 15.0)

    def step(self, action):
        """Returns (reward, done, info). Reward terms are per second, scaled by dt."""
        self._push_history()
        self._advance(action)
        error = self.ang_vel - self.cmd_ang_vel
        att_error = attitude_error(self.att, self.cmd_att)  # body frame, rad
        acc_error = self.proper_acc - self.cmd_proper_acc  # world frame, m/s^2
        thrust_cost = 0.0
        if self.command_mode == "acceleration":
            # thrust is the solver's internal output the policy replaces: the along-track acceleration covers it
            tracking_cost = self.rew["acc_coeff"] * float(np.sum(acc_error ** 2))
        else:
            if self.command_mode == "attitude":
                tracking_cost = (self.rew["roll_att_coeff"] * att_error[0] ** 2
                                 + self.rew["pitch_att_coeff"] * att_error[1] ** 2
                                 + self.rew["yaw_att_coeff"] * att_error[2] ** 2)
            else:
                tracking_cost = (self.rew["roll_vel_coeff"] * error[0] ** 2
                                 + self.rew["pitch_vel_coeff"] * error[1] ** 2
                                 + self.rew["yaw_vel_coeff"] * error[2] ** 2)
            thrust_error = (float(self.tri.motor_force()[0]) - self.cmd_thrust) / self.nominal.mass
            thrust_cost = self.rew["lin_accel_coeff"] * thrust_error ** 2
        oscillation_cost = self.rew["oscillate_coeff"] * float(np.sum((action - self.last_action) ** 2))
        reward = (tracking_cost + thrust_cost + oscillation_cost + self.rew["survive_coeff"]) * self.dt
        self.last_action = np.array(action, dtype=float)

        crashed = self._crashed()
        timed_out = self.step_index >= self.max_steps
        if crashed:
            reward += self.rew["crash_coeff"]
        self.ep_return += reward
        self.ep_length += 1
        self.ep_rate_sq_error += float(np.sum(error ** 2))
        self.ep_att_sq_error += float(np.sum(att_error ** 2))
        self.ep_acc_sq_error += float(np.sum(acc_error ** 2))
        path_error = np.array(self.reference.path_error(self.pos, self.step_index * self.dt))  # cross-track, vertical
        self.ep_path_abs += np.abs(path_error) * self.dt
        self.ep_path_sq += path_error ** 2
        info = {}
        if crashed or timed_out:
            info["episode"] = {"r": self.ep_return, "l": self.ep_length, "t": 0.0}
            info["crashed"] = crashed
            info["rate_rmse"] = math.sqrt(self.ep_rate_sq_error / max(self.ep_length, 1))
            info["att_rmse"] = math.sqrt(self.ep_att_sq_error / max(self.ep_length, 1))  # rad
            if self.guidance_mode != "tecs":  # TECS has no acceleration command
                info["acc_rmse"] = math.sqrt(self.ep_acc_sq_error / max(self.ep_length, 1))  # m/s^2, world
            path_rmse = np.sqrt(self.ep_path_sq / max(self.ep_length, 1))
            info["path_y_iae"], info["path_z_iae"] = float(self.ep_path_abs[0]), float(self.ep_path_abs[1])
            info["path_y_rmse"], info["path_z_rmse"] = float(path_rmse[0]), float(path_rmse[1])
            info["TimeLimit.truncated"] = timed_out and not crashed
        return reward, crashed or timed_out, info

    def _state(self):
        return state_vector(self.command_mode, self.ang_vel, self.proper_acc_x, self.cmd_ang_vel, self.cmd_att,
                            self.att, self.cmd_thrust, self.airspeed, self.alpha, self.proper_acc, self.cmd_proper_acc)

    def _push_history(self):
        """Store [x_t, a_{t-1}] before the vehicle advances, so the history seen at the next observation
        ends one step before it and never repeats the current state or last action."""
        if self.history_len > 0:
            self.history.append(np.concatenate((self._state(), self.last_action)))

    def observation(self):
        return np.concatenate((self._state(), self.last_action, self.parameters))

    def history_observation(self):
        """[x_k, a_{k-1}] for k = t-history_len ... t-1, oldest first, flattened."""
        return np.concatenate(self.history)


class TrirotorEnv(VecEnv):
    """Vectorized forward-flight environment. All vehicles step in this process."""

    def __init__(self, cfg_yaml, render=False, with_history=False):
        """with_history (Phase 2): append [x_k, a_{k-1}] for the history_len steps before the current one,
        so the observation is [x_t, a_{t-1}, e, history] and no state or action appears twice."""
        cfg = YAML(typ="safe").load(cfg_yaml) if isinstance(cfg_yaml, str) else cfg_yaml
        self.cfg = cfg
        space = cfg["observation_space"]
        self.state_size, self.act_size, self.env_size = space["state_obs_size"], space["act_size"], space["env_obs_size"]
        self.command_mode = space.get("command_mode", "rates")
        if self.command_mode not in COMMAND_MODES:
            raise ValueError("observation_space.command_mode must be one of {}, got '{}'".format(
                COMMAND_MODES, self.command_mode))
        if self.state_size != STATE_SIZES[self.command_mode]:
            raise ValueError("state_obs_size must be {} for command_mode {}".format(
                STATE_SIZES[self.command_mode], self.command_mode))
        guidance = cfg["simulation"].get("guidance", "tecs")
        if guidance not in GUIDANCE_MODES:
            raise ValueError("simulation.guidance must be one of {}, got '{}'".format(GUIDANCE_MODES, guidance))
        if self.command_mode == "acceleration" and guidance not in ("solver", "solver_indi"):
            raise ValueError("command_mode acceleration needs simulation.guidance solver or solver_indi (got '{}'): "
                             "the command is the solver's proper acceleration, TECS has none".format(guidance))
        self.bank = load_aero_bank(cfg)  # None: config without randomization.aero (old e layout)
        if (self.bank is not None and cfg["randomization"]["aero"].get("enabled", True)
                and guidance not in ("solver", "solver_indi")):
            raise ValueError("randomization.aero needs simulation.guidance solver or solver_indi (got '{}'): only "
                             "the flight condition solver is given the sampled aero model".format(guidance))
        privileged_wind = cfg.get("wind", {}).get("privileged", False)
        expected = env_param_size(cfg, self.bank)
        if self.env_size != expected:
            raise ValueError("env_obs_size must be {} ({} physical parameters{}{})".format(
                expected, len(PARAMETER_NAMES),
                " + {} aero coefficients".format(len(self.bank.varying)) if self.bank is not None else "",
                " + 3 wind" if privileged_wind else ""))
        self.obs_size = self.state_size + self.act_size + self.env_size  # the part the RMS covers
        self.history_len = int(space["history_len"]) if with_history else 0
        self.history_size = self.history_len * (self.state_size + self.act_size)
        num_envs = int(cfg["simulation"]["num_envs"])
        super().__init__(num_envs,
                         spaces.Box(-np.inf, np.inf, shape=(self.obs_size + self.history_size,), dtype=np.float32),
                         spaces.Box(-1.0, 1.0, shape=(self.act_size,), dtype=np.float32))
        self.nominal = GC.QuadcopterConstants(VEHICLE_ID)
        self.mixer = GC.TrirotorMixer(self.nominal)
        self.att_ctrl = GC.PX4FixedWingAttitudeController()
        self.rng = np.random.default_rng(int(cfg["simulation"]["seed"]))
        self.vehicles = [_Vehicle(cfg, self.nominal, self.mixer, self.att_ctrl, self.rng, self.history_len, self.bank)
                         for _ in range(num_envs)]
        self.running_rms = RunningMeanStd(shape=(self.obs_size,))
        self.obs_mean = np.zeros(self.obs_size)
        self.obs_var = np.ones(self.obs_size)
        self.update_running_rms = True
        self.actions = None
        self.privileged_actions = np.zeros((num_envs, self.act_size), dtype=np.float32)

    def _observations(self):
        raw = np.array([v.observation() for v in self.vehicles])
        if self.update_running_rms:
            self.running_rms.update(raw)
        obs = np.clip((raw - self.obs_mean) / np.sqrt(self.obs_var + 1e-8), -10.0, 10.0)
        if self.history_len > 0:
            # each history step is [x, a] and uses the RMS of the current x_t, a_{t-1}
            step = self.state_size + self.act_size
            mean = np.tile(self.obs_mean[:step], self.history_len)
            std = np.sqrt(np.tile(self.obs_var[:step], self.history_len) + 1e-8)
            hist = np.array([v.history_observation() for v in self.vehicles])
            obs = np.concatenate((obs, np.clip((hist - mean) / std, -10.0, 10.0)), axis=1)
        return obs.astype(np.float32)

    def reset(self):
        for v in self.vehicles:
            v.reset()
        return self._observations()

    def step_async(self, actions):
        self.actions = np.asarray(actions, dtype=float)

    def step_wait(self):
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = [{} for _ in range(self.num_envs)]
        for i, v in enumerate(self.vehicles):
            # the expert label for the observation the policy just acted on
            self.privileged_actions[i] = v.expert_action
            rewards[i], dones[i], infos[i] = v.step(self.actions[i])
            if dones[i]:
                v.reset()
        return self._observations(), rewards, dones, infos

    def getQuadPrivAct(self):
        return self.privileged_actions.copy()

    def get_obs_norm(self):
        return self.obs_mean, self.obs_var

    def set_obs_norm(self, mean, var):
        self.obs_mean, self.obs_var = np.array(mean), np.array(var)

    def update_rms(self):
        self.obs_mean, self.obs_var = self.running_rms.mean.copy(), self.running_rms.var.copy()

    def save_rms(self, save_dir, n_iter):
        os.makedirs(save_dir, exist_ok=True)
        np.savez(os.path.join(save_dir, "iter_{:05d}.npz".format(n_iter)), mean=self.obs_mean, var=self.obs_var)

    def load_rms(self, path):
        data = np.load(path)
        self.set_obs_norm(data["mean"], data["var"])

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)
        for v in self.vehicles:
            v.rng = self.rng
        return [seed] * self.num_envs

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(v, attr_name) for v in self.vehicles]

    def set_attr(self, attr_name, value, indices=None):
        for v in self.vehicles:
            setattr(v, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [getattr(v, method_name)(*method_args, **method_kwargs) for v in self.vehicles]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
