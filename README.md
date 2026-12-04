# A Learning-based Quadcopter Controller with Extreme Adaptation
This repo contains the code associated with the paper *A Learning-based Quadcopter Controller with Extreme Adaptation*

[![Cover](media/Cover.jpg)](https://youtu.be/kZEU8lxMZug?si=Y8grEiGLXqEeb2c6)

#### Paper and Video

If you use this code in an academic context, please cite the following publication:

Paper: [ A Learning-based Quadcopter Controller with Extreme Adaptation](https://arxiv.org/abs/2409.12949) 

Video: [YouTube](https://youtu.be/kZEU8lxMZug?si=Y8grEiGLXqEeb2c6)


```

@article{zhang2024learningbasedquadcoptercontrollerextreme,
   title={A Learning-based Quadcopter Controller with Extreme Adaptation},
   ISSN={1941-0468},
   url={http://dx.doi.org/10.1109/TRO.2025.3577037},
   DOI={10.1109/tro.2025.3577037},
   journal={IEEE Transactions on Robotics},
   publisher={Institute of Electrical and Electronics Engineers (IEEE)},
   author={Zhang, Dingqi and Loquercio, Antonio and Tang, Jerry and Wang, Ting-Hao and Malik, Jitendra and Mueller, Mark W.},
   year={2025},
   pages={1–17}
}
```


## Setup

To set up the codebase, follow these steps:

1. Make sure you are in the xadapt_ctrl folder
2. Run the following commands:

```bash
# Initialize git submodules
git submodule update --init --recursive

# Create and activate conda environment
conda env create -f environment.yml
conda activate xadap

# Install py3dmath package (optional here: src/simulateC.py and src/animate.py
# already put third_party/py3dmath and third_party/pyplot3d on the path themselves)
cd third_party/py3dmath
rm -rf py3dmath.egg-info
pip install -e .
cd ../..
```

Then build the compiled sim and run `src/simulateC.py` (below).

## Compiled fixed-wing sim (GeneralCode)

`src/simulateC.py` is a sanity check of the fixed-wing controllers and simulation from GeneralCode. This is used to validate that inhereted controllers and simulation interact with the environment as intended.

GeneralCode is the submodule `third_party/GeneralCode`, on the lab's `fixed-wing` branch. The pinned commit is `162f92d`, which is what `git submodule update` checks out. The bindings (`trirotor_sim/bindings.cpp`) wrap its `FixedWing` simulator (`FixedWing_T` with `FixedWingLogic`), `FixedWingController` (position control, flight condition solver, INDI, TECS), `FixedWingMixer` and the PX4 fixed-wing attitude/rate controllers.

```bash
git submodule update --init --depth 1 third_party/GeneralCode
git -C third_party/GeneralCode sparse-checkout set Common Components
```

Existing checkouts that were on `darpa-trirotor` need the new branch fetched first:

```bash
git -C third_party/GeneralCode fetch --depth 1 origin fixed-wing
git submodule update third_party/GeneralCode
make sim_clean && make sim
```

**Vehicle constants (Strix, vehicle 130) changed with the move from `darpa-trirotor`.** The sim and the controllers use the `fixed-wing` values. Runs trained on the old build flew the old ones, so retrain rather than compare:

| | `darpa-trirotor` | `fixed-wing` |
|---|---|---|
| inertia xx / yy / zz [kg m²] | 0.018 / 0.035 / 0.052 | 0.049 / 0.048 / 0.089 |
| position loop natural frequency x / y / z | 2 / 2 / 2 | 1 / 1 / 1 |
| position loop damping z | 1.0 | 0.7 |
| offboard attitude time constants x / y (`rates-*` only) | 0.4 / 0.4 | 0.2 / 0.3 |

The per-episode randomization scales these nominal values, so it is centered on them. The aero model, flight condition solver, INDI, TECS, PX4 attitude/rate controllers and the mixer math are unchanged. Two other changes:
- **Offboard attitude loop (`rates-*` variants).** It uses the fixed-wing law scheduled on airspeed. The old hover law and its integral are gone.
- **Attitude command quaternion encoding.** The range is ±2 and values saturate instead of wrapping, so a q0 ≈ 1 can no longer arrive as −1.

Build the module (inside the `xadap` env), then run:

```bash
sudo apt install cmake g++ libeigen3-dev   
pip install pybind11 cmake                 
make sim                                   # builds trirotor_sim/build/GeneralCode*.so
python src/simulateC.py                    # vehicle 130 (Strix), forward flight at 15 m/s trim, all controller variants
```

The variants are the offboard guidance (TECS, flight condition solver, or solver with INDI correction) paired with the onboard controller (rates or PX4 attitude):

| `--variants` name | Offboard | Onboard |
|---|---|---|
| `rates-solver` | position control + flight condition solver + offboard attitude loop | rate controller + mixer |
| `px4-solver` | position control + flight condition solver (plain NDI) | PX4 attitude + rate controllers |
| `rates-tecs` | TECS + offboard attitude loop | rate controller + mixer |
| `px4-tecs` | TECS | PX4 attitude + rate controllers |
| `px4-solver-indi` | as `px4-solver`, plus the solver's INDI residual correction | PX4 attitude + rate controllers |

**INDI setup.** `px4-solver-indi` is set up and fed exactly as the lab's `FixedWingLoiterFlightControl` node and `FixedWingLoiterSimulator` do it:
- `SetIndiFilter(1/100 Hz, 0.5 s)`; `--indi-tau` changes the time constant.
- `SetPropellerModel` from the vehicle constants.
- Each 100 Hz tick: thrust from the pusher's ESC RPM, then `UpdateIndiCorrection` with the telemetry accelerometer and the KF velocity and attitude, then `RunAttitudeSetpoint`.

The controllers are given zero wind, as in the lab code.

**Off-nominal flags.** These fly a vehicle that differs from the controllers' model:

| Flag | Effect |
|---|---|
| `--wind VX VY VZ` | steady wind in the sim; the controllers aren't told |
| `--mass-scale S` | simulated mass × S; the controllers keep the nominal mass |
| `--bank-row N` | aero coefficients from row N of `learning/env/aero_banks/strix.npz`, flown at that row's trim airspeed |
| `--ctrl-model matched \| nominal` | with `--bank-row`: the controllers get the row's coefficients (default) or the nominal ones |

```bash
python src/simulateC.py --variants px4-tecs px4-solver px4-solver-indi --mass-scale 1.2
python src/simulateC.py --variants px4-tecs px4-solver px4-solver-indi --bank-row 776 --ctrl-model nominal --velocity-change 1.5 15 5 3
```

Each variant prints:
- path error RMS (cross-track, vertical) and speed error RMS
- for INDI variants, the INDI correction (along airspeed, lateral, lift direction)

`make sim_clean` removes the build. Rerun `make sim` after changing anything in `trirotor_sim/` or the submodule.

## ⭐ Learning the Adaptive Controller ⭐

Training runs on the compiled fixed-wing sim (`learning/env/init_trirotor_env.py`). Both phases run through `learning/train.py`, and all settings are in `learning/hyperparam.yaml`.

### Prerequisites

1. Build the sim with `make sim` (see above). The training env imports `GeneralCode` from `trirotor_sim/build`.
2. Install the training stack in the `xadap` env. `ppo.py` needs stable-baselines3 1.5.0, which needs gym 0.21.0. The gym 0.21.0 `setup.py` has an invalid requirement that current pip rejects, so install a patched copy first:

```bash
wget https://files.pythonhosted.org/packages/source/g/gym/gym-0.21.0.tar.gz
tar xzf gym-0.21.0.tar.gz
sed -i 's/opencv-python>=3\./opencv-python>=3/' gym-0.21.0/setup.py
pip install ./gym-0.21.0
pip install stable-baselines3==1.5.0 torch==2.4.1 tensorboard==2.20.0 wandb==0.31.0 ruamel.yaml==0.17.40
```

3. Runs log to Weights & Biases. Run `wandb login` once, or set `WANDB_MODE=offline` (logs locally) or `WANDB_MODE=disabled` (no logging).

Run all commands below from the repo root (`fixed_wing_xadapt_ctrl/`). 

### Phase 1: train the teacher (PPO + behaviour cloning)

```bash
python -m learning.train --phase 1                          # budget from ppo.total_timesteps
python -m learning.train --phase 1 --seed 3 --total-timesteps 2000000
python -m learning.train --phase 1 --seed 0 --mode rates          # rate loop
python -m learning.train --phase 1 --seed 0 --mode attitude       # attitude loop
python -m learning.train --phase 1 --seed 0 --mode acceleration   # acceleration loop
```

| Flag | Default | Meaning |
|---|---|---|
| `--seed` | random (printed and logged) | seed for numpy, torch and the training env |
| `--total-timesteps` | `ppo.total_timesteps` | env steps to train for |
| `--mode` | `observation_space.command_mode` | `rates`, `attitude` or `acceleration` (see Command mode below). Sets `state_obs_size` to match; the run's `config.yaml` records the mode used |

Output goes to `learning/saved/PPO_<n>/`, where `<n>` increments with each run:

```
PPO_<n>/
├── Policy/iter_XXXXX.pth   # policy checkpoints; iter_00888 = best mean reward 
├── RMS/iter_XXXXX.npz      # observation normalisation that goes with each checkpoint
├── config.yaml             # copy of hyperparam.yaml used for the run
└── events.out.tfevents.*   # tensorboard logs
```

W&B group: `phase1`.

### Phase 2: train the student (DAgger)

Choose a Phase 1 run and checkpoint to use as the frozen teacher:

```bash
python -m learning.train --phase 2 --trial <n> --iter <i>   # teacher = saved/PPO_<n>/Policy/iter_<i>.pth
python -m learning.train --phase 2 --trial 9 --iter 888     # e.g. best checkpoint of PPO_9
```

| Flag | Default | Meaning |
|---|---|---|
| `--trial` | `1` | Phase 1 run number (`PPO_<trial>`) |
| `--iter` | `100` | teacher checkpoint (`iter_<iter>.pth`, `888` = best) |
| `--seed` | random | as in Phase 1 |
| `--total-timesteps` | `dagger.total_timesteps` | env steps to train for |
| `--mode` | the teacher's | optional check only: Phase 2 always uses the teacher run's `command_mode` (from `PPO_<trial>/config.yaml`), whatever `hyperparam.yaml` says, and stops if `--mode` differs from it |

The run loads the teacher together with its `RMS/iter_<i>.npz`, and both stay frozen. Before training, it prints a "teacher baseline" eval, which should roughly match that teacher's Phase 1 eval. If it does not, the checkpoint, the RMS file or the observation layout is wrong. The history encoder comes from `dagger.encoder`. Set `type: mlp` for a plain MLP over the flattened history, or `type: cnn` for a per-step projection followed by Conv1d layers along time.

Output goes to `learning/saved/Student_<n>/`:

```
Student_<n>/
├── Student/iter_XXXXX.pth  # history encoder weights; iter_00888 = best eval z-MSE
├── Deploy/iter_XXXXX.pt    # TorchScript: normalised [x_t, a_{t-1} | history] -> action
├── RMS/iter_XXXXX.npz      # Phase 1 normalisation (unchanged)
└── config.yaml             # hyperparam.yaml used, plus a `teacher:` entry for the PPO checkpoint
```

W&B group: `phase2`.

### Key settings (`learning/hyperparam.yaml`)

| Section | What it controls |
|---|---|
| `simulation` | `num_envs`, episode length `max_t`, `sim_dt`, latencies, offboard `guidance` (`tecs`, `solver`, `solver_indi` = solver + INDI correction as the lab code sets it up; `solver_indi` in the default config) and its `indi_time_const` (0.5 s, the lab's value) |
| `randomization` | per-episode ± ranges on mass, inertias, thrust/torque coefficients, motor time constant; `aero`: one aero-bank row per episode (see below) |
| `wind`, `turbulence` | steady wind (and whether the teacher gets it as privileged info), Dryden gusts |
| `velocity_change` | one switch per episode, at a uniform time in `switch_t`, from the trim line at V (15 m/s, or the aero row's trim speed) to a new line at `[V, vy, vz]` m/s, with `vy`, `vz` uniform within ± `lateral_max`, `vertical_max` m/s (episodes start at 100 m) |
| `observation_space` | `command_mode` (see below), `history_len` (Phase 2 history length), observation, action and latent sizes; `env_obs_size` is the size of `e` (see below) |
| `policy` | Phase 1 network sizes (`env_net_arch`, `pi_arch`, `vf_arch`) |
| `ppo` | Phase 1 `total_timesteps`, `BC_decay_timesteps` |
| `dagger` | Phase 2 encoder (`encoder.type`: `mlp` uses `hidden`, `cnn` uses `proj`, `channels`, `kernels`, `strides`), budget, optimiser, eval/save intervals |
| `rewards` | reward coefficients: `*_vel_coeff` (rate tracking, rates mode), `*_att_coeff` (attitude tracking, attitude mode), `acc_coeff` (proper-acceleration tracking, acceleration mode), thrust, oscillation, survival, crash |

Each run saves the exact config it used in `saved/<run>/config.yaml`.

**Aero randomization** (`randomization.aero`). `learning/env/aero_banks/strix.npz` is written by `AVLAnalysisTools/dr_batch.py env_bank_config.toml`. It holds 3147 AVL-derived Strix variants, with dihedral, wing camber and its position, washout and trim airspeed randomized. Each episode draws one row:
- **Simulator and guidance get the same coefficients.** The row's coefficients go to the simulator *and* to the guidance model. The guidance model also gets the sampled mass, and the INDI prop model the sampled prop constant, so the expert has the correct model. Only the flight-condition solver uses an aero model, so aero randomization needs `guidance: solver` or `solver_indi`. TECS is not set up for it.
- **Trim speed.** The row's trim airspeed (12–25 m/s) is the episode's trim speed V.
- **What stays nominal:** wing geometry and the coefficients the bank doesn't hold (CY_0, Cl_0, Cn_0, CD_q, stall terms). The inertia/prop/motor randomization runs on top, as before.

**Privileged parameters `e`** (the teacher's env encoder input). With `randomization.aero` in the config, every entry is raw and is z-scored only by the env's running mean/std, which is saved in `RMS/`. That's how the original xadapt fed its parameters:

| Entries | What |
|---|---|
| 7 | mass, inertia xx/yy/zz, prop thrust constant, torque/thrust ratio, motor time constant (sampled values) |
| 31 | the aero coefficients that vary across the bank, in `AeroBank.varying_names` order: the episode's row, or the nominal coefficients with `aero.enabled: false` |
| 3 | steady wind [m/s], if `wind.privileged` |

That makes `env_obs_size` 41. Configs without `randomization.aero`, such as runs made before it, keep the old 10-entry `e`: fractional deviations from nominal, then wind / `max_speed`. Their checkpoints still load in DAgger and simulateC.

**Command mode** (`observation_space.command_mode`). This setting chooses what the policy is commanded with. The expert (guidance → PX4 attitude → rate controller → mixer) is the same in every mode.

| Mode | Policy replaces | State x_t | `state_obs_size` | Tracking reward |
|---|---|---|---|---|
| `rates` (default) | rate controller + mixer | gyro, proper_acc_x, commanded body rates, cmd_thrust, airspeed, alpha | 10 | `*_vel_coeff` × rate error² |
| `attitude` | attitude + rate controller + mixer | gyro, proper_acc_x, commanded attitude quaternion, measured attitude quaternion, cmd_thrust, airspeed, alpha | 15 | `*_att_coeff` × body-frame attitude error² |
| `acceleration` | flight-condition solver (and its INDI correction) + attitude + rate controller + mixer | gyro, measured proper acceleration, commanded proper acceleration, measured attitude quaternion, airspeed, alpha | 15 | `acc_coeff` × proper-acceleration error² |

**Acceleration mode** follows GeneralCode's convention:
- **The command is the position controller's proper acceleration.** This is `cmd_proper_acc()`: world frame, z up, gravity included, after `SolveFlightCondition`'s 60 m/s² saturation and bank/minimum-lift limits. It reaches the policy with the same 30 ms latency as the expert's attitude setpoint.
- **INDI doesn't change the command.** INDI only corrects what the solver does with it, so the command is the same under `solver` and `solver_indi`. The model error INDI closes is the policy's to absorb.
- **Measured value:** the world-frame proper acceleration `dv/dt + g`.
- **Reward:** the lin_accel thrust term is dropped, since the along-track acceleration covers it.
- **Guidance:** the mode needs `guidance: solver` or `solver_indi`.

Quaternions are `(w, x, y, z)`, as in GeneralCode, with w ≥ 0. Every mode logs `rate_rmse` and `att_rmse` (rad) in its evals, plus `acc_rmse` (m/s²) under the solver guidance. Guidance assumes no wind, so in wind the commanded yaw follows the ground track while the aircraft crabs. If `yaw_att_coeff` penalises that too much, lower it.

### Checking a trained policy

`--policy` takes Phase 1 teachers (`.pth`) and Phase 2 students (`.pt`), one or several. The run folder's `RMS/` and `config.yaml` are loaded with each one.
- **Teacher:** sees `e` for the vehicle simulateC flies (`--mass-scale`, `--bank-row`, `--wind`), built in the layout its run trained with.
- **Student:** builds its history online.
- **Guidance:** `--policy-stacks` chooses the guidance the policies fly under, `px4-solver-indi` included.

```bash
python src/simulateC.py --policy learning/saved/PPO_<n>/Policy/iter_<i>.pth       # Phase 1 + stock variants
python src/simulateC.py --policy learning/saved/Student_<m>/Deploy/iter_<i>.pt    # Phase 2 + stock variants
python src/simulateC.py --variants none --policy learning/saved/PPO_<n>/Policy/iter_00888.pth \
                                                 learning/saved/Student_<m>/Deploy/iter_00888.pt  # teacher vs student
python src/simulateC.py --policy learning/saved/PPO_<n>/Policy/iter_<i>.pth --policy-stacks all --variants none
```

Policies trained with `command_mode: attitude` need the attitude setpoint, so they only fly on the `px4-*` stacks; simulateC rejects the `rates-*` stacks for them. On a px4 stack, simulateC also prints each policy's attitude-error RMS. Policies trained with `command_mode: acceleration` fly only on `px4-solver` and `px4-solver-indi`. On those stacks the offboard sends them `cmd_proper_acc()` in place of the attitude setpoint. Every solver variant also prints its proper-acceleration error RMS (world x, y, z).

## Docker Setup

If your operating system doesn't support environment of this project, docker is a great alternative.

First of all, you have to build the project and create an  image like so:

```bash
## Assuimg you are in the correct project directory
docker build -t xadaptctrl .
```
To use a shortcut, you may use the following command:

```bash
## Assuimg you are in the correct project directory
make docker_build
```


After the image is created, copy and paste the following command to the terminal to run the image:

```bash
## Assuimg you are in the correct project directory
xhost +
docker run -it --network host   --env="DISPLAY" --env="QT_X11_NO_MITSHM=1" --device=/dev/video0:/dev/video0 --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" --entrypoint /bin/bash xadaptctrl
```
> **_NOTE:_**  You only have to run xhost + once each time you log into the machine. These settings persist per login session.
To use a shortcut, you may use following command:

```bash
make docker_run
```
### Running the package at docker image

If you are in the docker image , this project is already sourced and the project can be run as the following command;

```bash
make sim && python3 src/simulateC.py
```
