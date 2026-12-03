"""GeneralCode's compiled simulator and controllers, flying vehicle 130 (Strix Stratosurfer: one pusher prop,
ailerons, elevator, rudder) in forward flight. Every controller variant is flown from the same perturbed 15 m/s
level-flight trim, and the results are overlaid.

  stock variants (onboard GeneralCode controllers)
      rates / solver   TrirotorFixedWingController.run              -> trirotorForwardWingCmd
                       (onboard fixed-wing rate controller + forward mixer: pusher, surfaces)
      px4 / solver     .run_attitude_setpoint                       -> trirotorAttitudeCmd
                       (onboard PX4 attitude + rate controllers -> surfaces, pusher)
      rates / TECS     .run_tecs                                    -> trirotorForwardWingCmd
      px4 / TECS       .run_tecs_attitude_setpoint                  -> trirotorAttitudeCmd
      px4 / solver+INDI  as px4 / solver, with the solver's INDI residual correction set up and fed as the lab's
                       TrirotorLoiterFlightControl node does: SetIndiFilter(1/100 Hz, --indi-tau, default 0.5 s),
                       SetPropellerModel from the vehicle constants, and each offboard tick
                       UpdateIndiCorrection(telemetry accel, KF vel/att, wind 0, thrust from ESC RPM)
                       before RunAttitudeSetpoint

  --policy PATH [PATH ...] [--policy-stacks px4-tecs ... | all]   trained policies in place of the onboard
      rate controller + mixer, built like learning/env/init_trirotor_env.py:
        Phase 1  learning/saved/PPO_<n>/Policy/iter_<i>.pth       teacher, sees the privileged parameters e
                                                                  (the nominal vehicle in still air here: e = 0)
        Phase 2  learning/saved/Student_<n>/Deploy/iter_<i>.pt    student (TorchScript), sees the state/action
                                                                  history instead of e
      Each run folder's RMS/iter_<i>.npz and config.yaml are loaded with it. Phase 1 and Phase 2 can be flown
      side by side: --policy PPO_3/Policy/iter_00888.pth Student_2/Deploy/iter_00888.pt

  --variants ;
      can be used to graph specific controller variants for a simulation

  --velocity-change T VX VY VZ ;
      at T s after release, track a new straight line at velocity V, starting from the planned switch point

  off-nominal vehicle (the offboard controllers keep their model unless --ctrl-model matched):
      --wind VX VY VZ        steady wind in the sim; the controllers are given no wind, as in the lab code
      --mass-scale S         simulated mass x S, controllers keep the nominal mass
      --bank-row N           simulated aero coefficients from row N of learning/env/aero_banks/strix.npz, flown at
                             that row's trim airspeed
      --ctrl-model M         with --bank-row: matched (default, controllers get the row's coefficients) or nominal
"""
from __future__ import print_function, division

import argparse
import collections
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.spatial.transform import Rotation as R

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this file is in src/
# compiled module, the repo root (learning/), then this repo's submodules in third_party/ (py3dmath, pyplot3d)
_THIRD_PARTY = os.path.join(REPO_DIR, "third_party")
sys.path[:0] = [os.path.join(REPO_DIR, "trirotor_sim", "build"), REPO_DIR,
                os.path.join(_THIRD_PARTY, "py3dmath"), _THIRD_PARTY]
try:
    import GeneralCode
except ImportError as e:
    sys.exit("Could not import the compiled GeneralCode module ({}). Run `make sim` first.".format(e))
from learning.env.reference import StraightReference
from learning.env.aero_bank import AeroBank

#==============================================================================
#CLI FLAGS
#=============================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--no-animate", action="store_true",
                    help="skip the 3D animation (it runs for a single policy on its own: --policy P --variants none)")
POLICY_STACKS = collections.OrderedDict([  # name -> (onboard, guidance, label)
    ("rates-solver", ("rates", "solver", "rates / solver")),
    ("px4-solver", ("px4", "solver", "px4 / solver")),
    ("rates-tecs", ("rates", "tecs", "rates / TECS")),
    ("px4-tecs", ("px4", "tecs", "px4 / TECS")),
    ("px4-solver-indi", ("px4", "solver-indi", "px4 / solver+INDI")),
])
parser.add_argument("--policy", nargs="+", default=[],
                    help="trained policies to fly in place of the onboard rate controller + mixer: Phase 1 "
                         "learning/saved/PPO_<n>/Policy/iter_<i>.pth and/or Phase 2 "
                         "learning/saved/Student_<n>/Deploy/iter_<i>.pt")
parser.add_argument("--policy-stacks", nargs="+", choices=list(POLICY_STACKS) + ["all"], default=["px4-tecs"],
                    help="offboard stacks to fly the policies under (default px4-tecs, the one they are trained under)")
parser.add_argument("--variants", nargs="+", choices=list(POLICY_STACKS) + ["all", "none"], default=["all"],
                    help="stock variants to fly (default all; none = only the policy variants)")
parser.add_argument("--velocity-change", nargs=4, type=float, metavar=("T", "VX", "VY", "VZ"),
                    help="at T s after release, switch the reference to velocity (VX, VY, VZ) [m/s], "
                         "a new straight line from the planned switch point")
parser.add_argument("--indi-tau", type=float, default=0.5,
                    help="INDI residual low-pass time constant [s] (px4-solver-indi; default 0.5, the lab's value)")
parser.add_argument("--wind", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("VX", "VY", "VZ"),
                    help="steady world-frame wind in the sim [m/s]; the controllers are given no wind (as the lab code)")
parser.add_argument("--mass-scale", type=float, default=1.0,
                    help="simulated mass x this; the controllers keep the nominal mass")
parser.add_argument("--bank-row", type=int,
                    help="fly the aero coefficients of this row of learning/env/aero_banks/strix.npz, at its trim airspeed")
parser.add_argument("--ctrl-model", choices=["matched", "nominal"], default="matched",
                    help="with --bank-row: the controllers' aero model is the row's (matched) or the nominal one")
args = parser.parse_args()
if "all" in args.policy_stacks:
    args.policy_stacks = list(POLICY_STACKS)
args.variants = list(POLICY_STACKS) if "all" in args.variants else [v for v in args.variants if v != "none"]
if not args.variants and not args.policy:
    parser.error("--variants none leaves nothing to fly without --policy")

np.random.seed(5)


def quat_from_ypr(ypr):
    """(yaw, pitch, roll) -> quaternion (w, x, y, z); same convention as GeneralCode's FromEulerYPR."""
    x, y, z, w = R.from_euler("ZYX", ypr).as_quat()
    return np.array([w, x, y, z])


def ypr_from_quat(q):
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_euler("ZYX")


#==============================================================================
# Simulation settings
#==============================================================================
dt = 0.002
endTime = 10  # [s] logged time after release
if args.velocity_change is not None:
    if not 0 < args.velocity_change[0] < endTime or np.linalg.norm(args.velocity_change[1:]) == 0:
        parser.error("--velocity-change needs 0 < T < {} s and a non-zero velocity".format(endTime))

dt_us = int(round(dt * 1e6))
offboardPeriod_us = 10000  # offboard controller at 100 Hz (mainLoopFrequency in the ROS loiter node)
radioDelay_us = 30000      # offboard -> vehicle command latency
warmup_us = 2000000        # held on the trim state while the actuators settle

#==============================================================================
# Vehicle (GeneralCode constants; fields of `consts` can be randomized here)
#==============================================================================
vehicleId = 130  # Strix Stratosurfer (QC_TYPE_STRATOSURFER), as learning/env/init_trirotor_env.py
consts = GeneralCode.QuadcopterConstants(vehicleId)  # nominal: what the offboard controllers are built from

# the simulated vehicle: nominal unless --mass-scale / --bank-row
simConsts = consts.copy()
simConsts.mass = consts.mass * args.mass_scale
ctrlConsts = consts.copy()  # aero coefficients of the offboard controllers' model (mass stays nominal)
bank = None
if args.bank_row is not None:
    bank = AeroBank()
    if not 0 <= args.bank_row < len(bank):
        parser.error("--bank-row must be in [0, {})".format(len(bank)))
    bank.apply_row(simConsts.simAeroCoeffs, args.bank_row)
    if args.ctrl_model == "matched":
        bank.apply_row(ctrlConsts.aeroCoeffs, args.bank_row)
wind = np.array(args.wind)

aeroOffset = np.array([consts.aeroRefPointToComOffset_x,
                       consts.aeroRefPointToComOffset_y,
                       consts.aeroRefPointToComOffset_z])
# offboard controllers use aeroCoeffs, the simulated plant uses simAeroCoeffs (as in the reference sim)
ctrlAeroModel = GeneralCode.LinearAerodynamicModel(consts.mass, GeneralCode.AIR_DENSITY,
                                                   consts.wingParams, ctrlConsts.aeroCoeffs, aeroOffset)
simAeroModel = GeneralCode.LinearAerodynamicModel(simConsts.mass, GeneralCode.AIR_DENSITY,
                                                  consts.wingParams, simConsts.simAeroCoeffs, aeroOffset)

cmdFlags = GeneralCode.FLAG_DISABLE_ONBOARD_STATE_SAFETY_CHECKS
groundWind = np.zeros(3)  # the wind the offboard controllers are given (the lab code passes zero without a pitot)

conditions = []
if np.any(wind):
    conditions.append("wind {} m/s".format(np.round(wind, 2).tolist()))
if args.mass_scale != 1.0:
    conditions.append("mass x{:g}".format(args.mass_scale))
if bank is not None:
    conditions.append("bank row {} ({}), controllers {}".format(args.bank_row, bank.describe(args.bank_row),
                                                                args.ctrl_model))
conditionLabel = "; ".join(conditions) if conditions else "nominal vehicle, still air"
print("Conditions:", conditionLabel)


def make_vehicle():
    """GeneralCode's Strix sim, set up as the training env builds it (simConsts: nominal unless off-nominal flags)."""
    timer = GeneralCode.ManualTimer()
    strix = GeneralCode.Strix(
        timer, simConsts.mass, np.array([consts.inertia_xx, consts.inertia_yy, consts.inertia_zz]),
        motor_position=np.array([-consts.dy2, 0.0, consts.dz]),  # dy2 behind the CG, dz above it
        motor_min_speed=0.0, motor_max_speed=consts.motorMaxSpeed,
        prop_thrust_from_speed_sqr=consts.propellerThrustFromSpeedSqr,
        prop_torque_from_speed_sqr=consts.propellerTorqueFromThrust * consts.propellerThrustFromSpeedSqr,
        motor_time_const=consts.motorTimeConst, motor_inertia=consts.motorInertia,
        aero_model=simAeroModel, vehicle_id=vehicleId, onboard_logic_period=dt)
    if np.any(wind):
        strix.set_wind(wind)
    return timer, strix


#==============================================================================
# Trim state and initial condition
#==============================================================================
airspeed = 15.0 if bank is None else bank.airspeed(args.bank_row)  # [m/s] trim speed along the reference
altitude = 100.0  # [m] as the training env (learning/env/init_trirotor_env.py START_ALTITUDE)
velTrim = np.array([airspeed, 0.0, 0.0])  # ground velocity, heading +x
pos0 = np.array([0.0, 0.0, altitude])
# level flight of the simulated vehicle (as the training env): required proper acceleration = gravity only, at
# the air velocity that gives velTrim over the ground
trim = GeneralCode.CoordinatedFlightConditionSolver(simAeroModel).solve(velTrim - wind, np.array([0.0, 0.0, 9.81]))
attTrim = trim.att
print("Trim at {:.2f} m/s: yaw/pitch/roll {} deg, alpha {:.2f} deg, thrust {:.3f}, status {}".format(
    airspeed, np.round(np.degrees(ypr_from_quat(attTrim)), 2), np.degrees(trim.alpha), trim.T,
    trim.status.name))

yprTrim = ypr_from_quat(attTrim)
yprInit = yprTrim + np.radians(np.random.uniform(-30, 30, 3))
attInit = quat_from_ypr(yprInit)
print("Initial yaw/pitch/roll {} deg (trim {} deg)".format(np.round(np.degrees(yprInit), 2),
                                                          np.round(np.degrees(yprTrim), 2)))


# the trim line from pos0, then, with --velocity-change T V, a new line from the planned switch point
# pos0 + velTrim * T at velocity V (the same for every variant, so they stay comparable). Same class as the
# training env's reference (learning/env/reference.py).
reference = (StraightReference(pos0, velTrim) if args.velocity_change is None else
             StraightReference(pos0, velTrim, args.velocity_change[0], args.velocity_change[1:]))


def trim_position(t_rel):
    """Where the vehicle would be if it flew the reference exactly (t_rel = time since release)."""
    return reference.position(t_rel)


def hold_reference(pos, t_rel):
    """Path following along the active straight segment: the closest point on the line, moving at the
    segment velocity, with no feedforward acceleration."""
    desPos, desVel = reference.closest(pos, t_rel)
    return desPos, desVel, np.zeros(3)


class TrainedPolicy:
    """A trained policy (learning/) in place of the onboard rate controller and mixer, fed exactly as
    learning/env/init_trirotor_env.py feeds it: commanded body rates -> policy -> manual command, every step.

    Phase 1 (.pth, PartitionedPolicy): normalised [x_t, a_{t-1}, e]. e is the privileged parameter vector of the
        flown vehicle (--mass-scale, --bank-row, --wind), built as the run's env builds it: randomization.aero runs
        raw (mass, inertia, prop, motor values, the aero coefficients, wind [m/s]); older runs as fractional
        deviations from nominal, then wind / max_speed.
    Phase 2 (.pt, TorchScript DeployPolicy): normalised [x_t, a_{t-1} | x_k, a_{k-1} for k = t-H ... t-1],
        history oldest first, each step normalised with the RMS of [x_t, a_{t-1}] (as TrirotorEnv)."""

    def __init__(self, path):
        import torch
        from ruamel.yaml import YAML
        from learning.env import init_trirotor_env as env
        self.env, self.torch = env, torch

        path = os.path.abspath(path)
        run_dir = os.path.dirname(os.path.dirname(path))  # learning/saved/PPO_<n> or Student_<n>
        iteration = os.path.splitext(os.path.basename(path))[0]
        self.phase = 2 if path.endswith(".pt") else 1
        self.label = "P{} {} {}".format(self.phase, os.path.basename(run_dir), iteration)

        cfg = YAML(typ="safe").load(open(os.path.join(run_dir, "config.yaml")))
        sim, space = cfg["simulation"], cfg["observation_space"]
        if abs(float(sim["sim_dt"]) - dt) > 1e-9:
            raise ValueError("policy trained at sim_dt {}, simulateC runs at dt {}".format(sim["sim_dt"], dt))
        if int(space["act_size"]) != env.ACTION_SIZE:
            raise ValueError("{} has {} outputs; vehicle {} needs {} (pusher, ailerons R/L, elevator, rudder): "
                             "was it trained on another vehicle?".format(path, space["act_size"], vehicleId,
                                                                         env.ACTION_SIZE))
        self.command_mode = space.get("command_mode", "rates")  # older configs: rates
        self.step_size = int(space["state_obs_size"]) + int(space["act_size"])  # [x_t, a_{t-1}]
        env_size = int(space["env_obs_size"])

        rms = np.load(os.path.join(run_dir, "RMS", iteration + ".npz"))
        if rms["mean"].shape[0] != self.step_size + env_size:
            raise ValueError("RMS size {} does not match config.yaml's observation size {}".format(
                rms["mean"].shape[0], self.step_size + env_size))
        self.obs_mean, self.obs_std = rms["mean"], np.sqrt(rms["var"] + 1e-8)

        if self.phase == 1:
            from learning.policy import PartitionedPolicy
            saved = torch.load(path, map_location="cpu", weights_only=False)
            self.policy = PartitionedPolicy(**saved["data"])
            self.policy.action_net = torch.nn.Sequential(self.policy.action_net, torch.nn.Tanh())  # as Phase 1
            self.policy.load_state_dict(saved["state_dict"], strict=True)
            self.policy.eval()
            if self.policy.observation_space.shape[0] != self.step_size + env_size:
                raise ValueError("config.yaml observation size {} does not match the policy's {}".format(
                    self.step_size + env_size, self.policy.observation_space.shape[0]))
            # e for the flown vehicle, as that run's env builds it
            wind_cfg = cfg.get("wind", {})
            bank_cfg = env.load_aero_bank(cfg)
            if bank_cfg is not None:
                # randomization.aero runs: raw physical parameters, the flown aero coefficients (the bank's
                # varying columns), then the steady wind [m/s] if privileged
                parts = [np.array([float(getattr(simConsts, n)) for n in env.PARAMETER_NAMES]),
                         bank_cfg.varying_values(simConsts.simAeroCoeffs)]
                if wind_cfg.get("privileged", False):
                    parts.append(wind)
                self.parameters = np.concatenate(parts)
            else:
                # older runs: fractional deviations from nominal (only the mass can differ here), then the steady
                # wind / max_speed if privileged
                self.parameters = np.zeros(env_size)
                self.parameters[env.PARAMETER_NAMES.index("mass")] = args.mass_scale - 1.0
                if wind_cfg.get("privileged", False):
                    scale = float(wind_cfg.get("max_speed", 0.0)) or 1.0
                    self.parameters[len(env.PARAMETER_NAMES):len(env.PARAMETER_NAMES) + 3] = wind / scale
            if self.parameters.shape[0] != env_size:
                raise ValueError("built e has {} entries, config.yaml's env_obs_size is {}".format(
                    self.parameters.shape[0], env_size))
        else:
            self.policy = torch.jit.load(path, map_location="cpu").eval()
            self.history_len = int(space["history_len"])
            self.history = collections.deque(maxlen=self.history_len)
            self.hist_mean = np.tile(self.obs_mean[:self.step_size], self.history_len)
            self.hist_std = np.tile(self.obs_std[:self.step_size], self.history_len)
            with torch.no_grad():  # fails here, not mid-flight, if the history length does not match
                self.policy(torch.zeros(1, self.step_size * (1 + self.history_len)))

        self.com_delay = int(round(float(sim["com_latency"]) / dt))
        self.att_ctrl = GeneralCode.PX4FixedWingAttitudeController()
        # until the first offboard delivery: the trim setpoint (an acceleration policy gets the trim acceleration)
        self.mode = "acceleration" if self.command_mode == "acceleration" else "attitude"
        self.cmd_att, self.cmd_thrust = self._limit(attTrim), float(trim.T)
        self.cmd_ang_vel = np.zeros(3)
        self.cmd_proper_acc = env.PROPER_ACC_LEVEL.copy()  # acceleration mode: trim, level and unaccelerated
        self.att_error = np.zeros(3)  # body-frame attitude error to the setpoint [rad], for the summary
        self.prev_vel = velTrim.copy()
        self.last_action = np.zeros(env.ACTION_SIZE)
        self.queue = collections.deque()

    def _limit(self, att):
        """Same pitch/roll limits the onboard attitude-setpoint mode applies."""
        yaw, pitch, roll = self.env.ypr_from_quat(att)
        return self.env.quat_from_ypr(yaw, np.clip(pitch, -consts.stabilizeMaxPitch, consts.stabilizeMaxPitch),
                                      np.clip(roll, -consts.stabilizeMaxRoll, consts.stabilizeMaxRoll))

    def deliver(self, payload):
        """Offboard ("attitude", att, thrust), ("rates", ang_vel, thrust) or ("acceleration", proper_acc, thrust),
        after the radio delay. proper_acc is the solver's cmd_proper_acc: world frame, z up, gravity included."""
        self.mode, value, thrust = payload
        self.cmd_thrust = float(thrust)
        if self.mode == "acceleration":
            self.cmd_proper_acc = np.array(value, dtype=float)
        elif self.mode == "attitude":
            self.cmd_att = self._limit(value)
        else:
            self.cmd_ang_vel = np.array(value, dtype=float)

    def _act(self, state):
        """[x_t, a_{t-1}] (raw) -> action, in the training observation layout."""
        if self.phase == 1:
            raw = np.concatenate((state, self.parameters))
            obs = np.clip((raw - self.obs_mean) / self.obs_std, -10.0, 10.0).astype(np.float32)
            action, _ = self.policy.predict(obs, deterministic=True)
            return np.asarray(action, dtype=float)
        if not self.history:  # first step: no past yet, repeat the current one
            self.history.extend([state] * self.history_len)
        current = np.clip((state - self.obs_mean[:self.step_size]) / self.obs_std[:self.step_size], -10.0, 10.0)
        past = np.clip((np.concatenate(self.history) - self.hist_mean) / self.hist_std, -10.0, 10.0)
        with self.torch.no_grad():
            x = self.torch.as_tensor(np.concatenate((current, past)), dtype=self.torch.float32)[None]
            action = self.policy(x)[0].numpy()
        # the history seen at the next step ends with this step's [x_t, a_{t-1}] (TrirotorEnv._push_history)
        self.history.append(state)
        return action.astype(float)

    def step(self, tri):
        """One onboard step: observation (training order) -> action -> manual command. Returns the commanded rates."""
        env = self.env
        att, vel, ang_vel = tri.attitude(), tri.velocity(), tri.angular_velocity()
        airspeed_b = env.rotate_to_body(att, vel - wind)  # true airspeed, as the env observes it
        airspeed = float(np.linalg.norm(airspeed_b))
        alpha = np.arctan2(-airspeed_b[2], airspeed_b[0])
        proper_acc = (vel - self.prev_vel) / dt + env.PROPER_ACC_LEVEL  # world frame, as the env
        proper_acc_x = env.rotate_to_body(att, proper_acc)[0]
        self.prev_vel = vel
        if self.mode == "attitude":
            self.cmd_ang_vel = self.att_ctrl.desired_angular_velocity(self.cmd_att, att, airspeed, 0.0)
            self.att_error = env.attitude_error(att, self.cmd_att)

        state = np.concatenate((env.state_vector(self.command_mode, ang_vel, proper_acc_x, self.cmd_ang_vel,
                                                 self.cmd_att, att, self.cmd_thrust, airspeed, alpha,
                                                 proper_acc, self.cmd_proper_acc),
                                self.last_action))
        self.last_action = self._act(state)

        self.queue.append(env.actuator_message(consts, self.last_action))
        if len(self.queue) > self.com_delay:
            tri.set_command_radio_msg(self.queue.popleft())
        return self.cmd_ang_vel


#==============================================================================
# Controller variants: each returns a function vehicle -> (cmd_ang_vel, radio message)
#==============================================================================
def forward_controller(onboard, guidance, policy=None):
    fw = consts.fixedWingControlConsts
    tc = consts.tecsControlConsts
    lg = consts.lateralGuidanceConsts
    ctrl = GeneralCode.TrirotorFixedWingController(ctrlAeroModel)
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
    period = offboardPeriod_us * 1e-6
    lastGood = [attTrim, trim.T]  # attitude setpoint held if the solver goes degenerate
    indi = guidance == "solver-indi"
    if indi:
        # as the lab's TrirotorLoiterFlightControl node (ExampleVehicleStateMachine): filter at the offboard
        # rate, prop model from the vehicle constants
        ctrl.set_indi_filter(period, args.indi_tau)
        ctrl.set_propeller_model(consts.propellerThrustFromSpeedSqr, consts.propellerDiameter,
                                 consts.propAirspeedModel.thrustFalloff1, consts.propAirspeedModel.thrustFalloff2)

    # with a trained policy onboard, the offboard output goes to it as a plain payload instead of a radio command
    def attitude_message(thrust, desAtt):
        if policy is not None:
            return ("attitude", desAtt, thrust)
        return GeneralCode.make_attitude_command(cmdFlags, thrust, desAtt)

    def rates_message(thrust, angVel):
        if policy is not None:
            return ("rates", angVel, thrust)
        return GeneralCode.make_forward_wing_command(cmdFlags, thrust, angVel)

    def command(tri, t_rel):
        pos, vel, att = tri.position(), tri.velocity(), tri.attitude()
        desPos, desVel, desAcc = hold_reference(pos, t_rel)
        if guidance == "tecs" and onboard == "px4":
            desAtt, thrust = ctrl.run_tecs_attitude_setpoint(pos, vel, att, desPos, desVel, desAcc,
                                                             groundWind, period)
            return np.zeros(3), attitude_message(thrust, desAtt)
        if guidance == "tecs":
            angVel, thrust = ctrl.run_tecs(pos, vel, att, desPos, desVel, desAcc, groundWind, period)
            return angVel, rates_message(thrust, angVel)
        if onboard == "px4":
            if indi:
                # the lab node's sequence: thrust from the ESC RPM, then the residual from the telemetry
                # accelerometer and KF velocity/attitude, then the solver
                tel = tri.telemetry()
                T0 = ctrl.propeller_thrust(tel["omega"], tel["velocity"], tel["attitude"], groundWind)
                ctrl.update_indi_correction(tel["accel"], tel["velocity"], tel["attitude"], groundWind, T0)
            # like the lab's TrirotorLoiterFlightControl node: hold the last good setpoint if the solver
            # is degenerate, fly the best effort if it can't bracket a solution
            desAtt, thrust, status = ctrl.run_attitude_setpoint(pos, vel, desPos, desVel, desAcc,
                                                                groundWind)
            if status == GeneralCode.SolveStatus.DEGENERATE:
                desAtt, thrust = lastGood
            else:
                lastGood[:] = [desAtt, thrust]
            if policy is not None and policy.command_mode == "acceleration":
                # the policy replaces the solver too: it gets the position controller's proper acceleration after
                # the solver's limits (world frame), the same with or without the INDI correction
                return np.zeros(3), ("acceleration", ctrl.cmd_proper_acc(), thrust)
            return np.zeros(3), attitude_message(thrust, desAtt)
        angVel, thrust = ctrl.run(pos, vel, att, desPos, desVel, desAcc, groundWind, period)
        return angVel, rates_message(thrust, angVel)

    if policy is not None:
        command.deliver = policy.deliver
        command.onboard = policy.step
        command.policy = policy
    if indi:
        command.indi_correction = ctrl.indi_correction
    if guidance != "tecs":  # the solver stacks' commanded proper acceleration, for the tracking summary
        command.cmd_proper_acc = ctrl.cmd_proper_acc
    return command


variants = collections.OrderedDict([
    ("rates / solver", lambda: forward_controller("rates", "solver")),
    ("px4 / solver", lambda: forward_controller("px4", "solver")),
    ("rates / TECS", lambda: forward_controller("rates", "tecs")),
    ("px4 / TECS", lambda: forward_controller("px4", "tecs")),
    ("px4 / solver+INDI", lambda: forward_controller("px4", "solver-indi")),
])
selected = [POLICY_STACKS[v][2] for v in args.variants]  # --variants, same names as --policy-stacks
variants = collections.OrderedDict((name, make) for name, make in variants.items() if name in selected)
for policy_path in args.policy:
    loaded = TrainedPolicy(policy_path)  # loads once up front, so a bad file fails before any flight
    label = loaded.label
    for stack in args.policy_stacks:
        onboard, guidance, stack_label = POLICY_STACKS[stack]
        if loaded.command_mode == "attitude" and onboard != "px4":
            parser.error("{} takes attitude commands, so it only flies on the px4-* stacks (not {})".format(
                policy_path, stack))
        if loaded.command_mode == "acceleration" and (onboard != "px4" or guidance == "tecs"):
            parser.error("{} takes acceleration commands, so it only flies on px4-solver / px4-solver-indi "
                         "(not {})".format(policy_path, stack))
        # a fresh policy per variant: its history and command queue start empty
        variants["{} / {}".format(label, stack_label)] = (
            lambda o=onboard, g=guidance, p=policy_path: forward_controller(o, g, TrainedPolicy(p)))


#==============================================================================
# Run one variant
#==============================================================================
def set_state(tri, pos, vel, att, angVel):
    """Set the true state and start the onboard estimator at it."""
    tri.set_position(pos)
    tri.set_velocity(vel)
    tri.set_attitude(att)
    tri.set_angular_velocity(angVel)
    tri.set_kf_position(pos)
    tri.set_kf_velocity(vel)
    tri.set_kf_attitude(att)
    tri.set_kf_angular_velocity(angVel)


def run_variant(make_command):
    timer, tri = make_vehicle()
    command = make_command()
    deliver = getattr(command, "deliver", tri.set_command_radio_msg)  # a trained policy takes its own delivery
    numSteps = int(endTime / dt)
    h = {k: np.zeros([numSteps, n]) for k, n in [
        ("time", 1), ("pos", 3), ("posErr", 3), ("vel", 3), ("att", 3), ("angVel", 3),
        ("pusher", 1), ("aileron", 2), ("tail", 2), ("cmdAngVel", 3), ("attErr", 3),
        ("pathErr", 2), ("speedErr", 1), ("indi", 3), ("accErr", 3)]}
    policy = getattr(command, "policy", None)
    indi_correction = getattr(command, "indi_correction", None)
    cmd_proper_acc = getattr(command, "cmd_proper_acc", None)  # solver stacks only

    set_state(tri, trim_position(-warmup_us * 1e-6), velTrim, attTrim, np.zeros(3))
    radioQueue = collections.deque()  # (delivery time [us], radio message)
    # the solver's commanded proper acceleration, delayed as the radio message it goes out with, vs the measured
    # one (world frame, gravity included, as the training env)
    accQueue = collections.deque()
    cmdAcc = np.array([0.0, 0.0, 9.81])
    prevVel = velTrim.copy()
    offboardElapsed_us = 0
    cmdAngVel = np.zeros(3)
    released = False
    index = 0

    while index < numSteps:
        # physics + onboard logic, then advance time (same order as the reference sim)
        tri.run()

        timer.advance_us(dt_us)
        t_us = timer.micro_seconds()
        t_rel = (t_us - warmup_us) * 1e-6  # time since release

        if not released:
            if t_us < warmup_us:  # warm-up: hold the trim state while the actuators settle
                set_state(tri, trim_position(t_rel), velTrim, attTrim, np.zeros(3))
            else:                 # release with the perturbed attitude
                set_state(tri, trim_position(t_rel), velTrim, attInit, np.zeros(3))
                released = True

        # offboard controller on the true state; keep the onboard KF on the true state too
        offboardElapsed_us += dt_us
        if offboardElapsed_us > offboardPeriod_us:
            offboardElapsed_us -= offboardPeriod_us
            tri.set_kf_position(tri.position())
            tri.set_kf_velocity(tri.velocity())
            tri.set_kf_attitude(tri.attitude())
            cmdAngVel, msg = command(tri, t_rel)
            radioQueue.append((t_us + radioDelay_us, msg))
            if cmd_proper_acc is not None:
                accQueue.append((t_us + radioDelay_us, np.array(cmd_proper_acc(), dtype=float)))

        # deliver commands whose radio delay has elapsed
        while radioQueue and radioQueue[0][0] <= t_us:
            deliver(radioQueue.popleft()[1])
        while accQueue and accQueue[0][0] <= t_us:
            cmdAcc = accQueue.popleft()[1]
        vel = tri.velocity()
        properAcc = (vel - prevVel) / dt + np.array([0.0, 0.0, 9.81])
        prevVel = vel

        # a trained policy in place of the onboard rate controller + mixer runs every step
        if hasattr(command, "onboard"):
            cmdAngVel = command.onboard(tri)

        if not released or t_rel <= 0:
            continue  # warm-up is not logged

        #record state history
        h["time"][index] = t_rel
        h["pos"][index] = tri.position()
        h["posErr"][index] = tri.position() - trim_position(t_rel)
        h["vel"][index] = tri.velocity()
        h["att"][index] = tri.euler_ypr()
        h["angVel"][index] = tri.angular_velocity()
        h["pusher"][index] = tri.motor_force()[0]
        h["aileron"][index] = tri.aileron_angles()
        h["tail"][index] = tri.tail_angles()
        h["cmdAngVel"][index] = cmdAngVel
        if policy is not None:
            h["attErr"][index] = policy.att_error
        # path following against the active reference line, and ground speed against its speed
        h["pathErr"][index] = reference.path_error(tri.position(), t_rel)
        h["speedErr"][index] = np.linalg.norm(tri.velocity()) - np.linalg.norm(reference.segment(t_rel)[2])
        if indi_correction is not None:
            h["indi"][index] = indi_correction()
        if cmd_proper_acc is not None:
            h["accErr"][index] = properAcc - cmdAcc
        index += 1
    return h


results = collections.OrderedDict()
for name, make_command in variants.items():
    results[name] = run_variant(make_command)
    h = results[name]
    print("{:40s} final pos err (x, y, z) {} m, speed {:.2f} m/s, yaw/pitch/roll {} deg".format(
        name, np.round(h["posErr"][-1], 3), np.linalg.norm(h["vel"][-1]),
        np.round(np.degrees(h["att"][-1]), 2)))
    print("{:40s} path error RMS (cross-track, vertical) {} m, speed error RMS {:.3f} m/s".format(
        "", np.round(np.sqrt(np.mean(h["pathErr"] ** 2, axis=0)), 3), float(np.sqrt(np.mean(h["speedErr"] ** 2)))))
    if np.any(h["indi"]):
        print("{:40s} INDI correction RMS (along airspeed, lateral, lift) {} m/s^2, final {}".format(
            "", np.round(np.sqrt(np.mean(h["indi"] ** 2, axis=0)), 3), np.round(h["indi"][-1], 3)))
    if np.any(h["accErr"]):
        # solver stacks: measured vs commanded proper acceleration (what an acceleration-mode policy tracks)
        print("{:40s} proper acceleration error RMS (x, y, z world) {} m/s^2".format(
            "", np.round(np.sqrt(np.mean(h["accErr"] ** 2, axis=0)), 3)))
    if np.any(h["attErr"]):
        # a policy on a px4 stack (stock variants leave attErr at zero): tracking of the offboard attitude
        # setpoint after release
        print("{:40s} attitude error RMS (roll, pitch, yaw) {} deg".format(
            "", np.round(np.degrees(np.sqrt(np.mean(h["attErr"] ** 2, axis=0))), 2)))

#==============================================================================
# Make the plots (one colour per variant)
#==============================================================================
deg = 180 / np.pi
panels = [  # (column, row, label, function of history)
    (0, 0, 'x - trim [m]', lambda h: h["posErr"][:, 0]),
    (0, 1, 'y err [m]', lambda h: h["posErr"][:, 1]),
    (0, 2, 'z err [m]', lambda h: h["posErr"][:, 2]),
    (0, 3, 'Speed [m/s]', lambda h: np.linalg.norm(h["vel"], axis=1)),
    (0, 4, 'Roll [deg]', lambda h: h["att"][:, 2] * deg),
    (0, 5, 'Pitch [deg]', lambda h: h["att"][:, 1] * deg),
    (0, 6, 'Yaw [deg]', lambda h: h["att"][:, 0] * deg),
    (1, 0, 'p [rad/s]', lambda h: h["angVel"][:, 0]),
    (1, 1, 'q [rad/s]', lambda h: h["angVel"][:, 1]),
    (1, 2, 'r [rad/s]', lambda h: h["angVel"][:, 2]),
    (1, 3, 'Pusher thrust [N]', lambda h: h["pusher"][:, 0]),
    (1, 4, 'Aileron (right)\n[deg]', lambda h: h["aileron"][:, 0] * deg),
    (1, 5, 'Elevator [deg]', lambda h: h["tail"][:, 0] * deg),
    (1, 6, 'Rudder [deg]', lambda h: h["tail"][:, 1] * deg),
]
trimLines = {(0, 3): np.linalg.norm(velTrim), (0, 4): yprTrim[2] * deg,
             (0, 5): yprTrim[1] * deg, (0, 6): yprTrim[0] * deg}
# with --velocity-change, speed and heading reference over time instead of the constant trim lines
refLines = {}
if args.velocity_change is not None:
    tRef = next(iter(results.values()))["time"].flatten()
    velRef = np.array([reference.segment(t)[2] for t in tRef])
    refLines = {(0, 3): np.linalg.norm(velRef, axis=1),
                (0, 6): yprTrim[0] * deg + np.degrees(np.arctan2(velRef[:, 1], velRef[:, 0]))}

fig, ax = plt.subplots(7, 2, sharex=True, figsize=(13, 14))
fig.suptitle("simulateC: vehicle {} (Strix), controller variants ({})".format(vehicleId, conditionLabel))
for col, row, label, f in panels:
    a = ax[row, col]
    for i, (name, h) in enumerate(results.items()):
        a.plot(h["time"], f(h), color='C{}'.format(i), label=name, lw=1)
    if (col, row) in refLines:
        a.plot(tRef, refLines[(col, row)], ls='--', color='k', lw=0.8)
    elif (col, row) in trimLines:
        a.axhline(trimLines[(col, row)], ls='--', color='k', lw=0.8)
    a.set_ylabel(label)
ax[0, 0].legend(loc='upper right', fontsize=7)
for col in range(2):
    ax[-1, col].set_xlabel('Time [s]')
    ax[0, col].set_xlim([0, endTime])
fig.tight_layout()

plt.show()

#==============================================================================
# Save the data (data/strix_data.csv; one block of rows per variant)
#==============================================================================
frames = []
for name, h in results.items():
    frames.append(pd.DataFrame({
        'Variant': name,
        'Time': h["time"].flatten(),
        'PosX': h["pos"][:, 0],
        'PosY': h["pos"][:, 1],
        'PosZ': h["pos"][:, 2],
        'VelX': h["vel"][:, 0],
        'VelY': h["vel"][:, 1],
        'VelZ': h["vel"][:, 2],
        'Yaw': h["att"][:, 0],
        'Pitch': h["att"][:, 1],
        'Roll': h["att"][:, 2],
    }))
data_path = os.path.join(REPO_DIR, 'data', 'strix_data.csv')
os.makedirs(os.path.dirname(data_path), exist_ok=True)
pd.concat(frames).to_csv(data_path, index=False)
print("Saved {}".format(data_path))

#==============================================================================
# Animate a policy flown on its own (--policy P --variants none, one policy and stack): view moving with
# the vehicle (vehicle centred, axes and reference line scroll)
#==============================================================================
def animation_history(name):
    """(times, positions 3xN, attitudes 3x3xN) of one variant, from the saved CSV."""
    from pyplot3d.utils import ypr_to_R

    data = pd.read_csv(data_path)
    data = data[data['Variant'] == name]
    times = data['Time'].values
    posHistory = data[['PosX', 'PosY', 'PosZ']].values
    attHistory = data[['Yaw', 'Pitch', 'Roll']].values
    x = posHistory.T
    steps = len(times)

    Rm = np.zeros((3, 3, steps))
    for i in range(steps):
        Rm[:, :, i] = ypr_to_R(attHistory[i, :], degrees=False)
    return times, x, Rm


if args.no_animate:
    pass
elif args.policy and not args.variants:
    from animate import animate_forward_flight_history

    name = next(iter(results))
    times, x, Rm = animation_history(name)
    animate_forward_flight_history(times, x, Rm, ref_point=pos0, ref_dir=velTrim,
                                   reference=lambda t: reference.segment(t)[0::2],
                                   speeds=np.linalg.norm(results[name]["vel"], axis=1))
else:
    print("Animation skipped: it runs for a policy on its own (--policy ... --variants none).")
