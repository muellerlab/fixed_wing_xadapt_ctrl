// pybind11 bindings GeneralCode to Python as module `GeneralCode`.
// inheriting the function of the fixed-wing simulation and controllers from GeneralCode (fixed-wing branch),
// to use in the learning environment
// Vectors go in/out as numpy arrays; quaternions are (w, x, y, z).
#include <array>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

#include <Eigen/Dense>

#include "Common/DataTypes/RadioTypes.hpp"
#include "Common/DataTypes/TelemetryPacket.hpp"
#include "Common/Math/Rotation.hpp"
#include "Common/Math/Vec3.hpp"
#include "Common/Time/ManualTimer.hpp"
#include "Components/Logic/FixedWingMixer.hpp"
#include "Components/Logic/PX4FixedWingAngularVelocityController.hpp"
#include "Components/Logic/PX4FixedWingAttitudeController.hpp"
#include "Components/Logic/QuadcopterConstants.hpp"
#include "Components/Offboard/CoordinatedFlightConditionSolver.hpp"
#include "Components/Offboard/FixedWingController.hpp"
#include "Components/Offboard/LinearAerodynamicModel.hpp"
#include "Components/Offboard/QuadcopterController.hpp"
#include "Components/Simulation/DrydenTurbulenceModel.hpp"
#include "Components/Simulation/FixedWing_T.hpp"

namespace py = pybind11;

using Consts = Onboard::QuadcopterConstants;
using AeroCoeffs = Consts::AerodynamicCoefficients;
using RawMessage = RadioTypes::RadioMessageDecoded::RawMessage;

namespace {
Vec3d V(Eigen::Vector3d const &v) { return Vec3d(v.x(), v.y(), v.z()); }
Eigen::Vector3d E(Vec3d const &v) { return Eigen::Vector3d(v.x, v.y, v.z); }
Rotationd Q(Eigen::Vector4d const &q) {
  Rotationd r(q[0], q[1], q[2], q[3]);
  r.Normalise();
  return r;
}
Eigen::Vector4d Q(Rotationd const &r) { return Eigen::Vector4d(r[0], r[1], r[2], r[3]); }
Vec3f Vf(Eigen::Vector3d const &v) { return Vec3f(float(v.x()), float(v.y()), float(v.z())); }
Eigen::Vector3d Ef(Vec3f const &v) { return Eigen::Vector3d(v.x, v.y, v.z); }
Rotationf Qf(Eigen::Vector4d const &q) { return Rotationf(Q(q)); }
// inverse of ServoCalibration::CmdFromNormalized
float NormalizedFromCmd(Consts::ServoCalibration const &s, float cmd) {
  float const offset = cmd - s.zeroCmd;
  float const toMax = s.maxCmd - s.zeroCmd;
  if (offset * toMax >= 0.0f) {
    return toMax != 0.0f ? offset / toMax : 0.0f;
  }
  float const toMin = s.minCmd - s.zeroCmd;
  return toMin != 0.0f ? -offset / toMin : 0.0f;
}

}  // namespace

// float[2] struct members as read/write 2-element lists
#define ARRAY2_FIELD(cls, type, name)                                              \
  def_property(                                                                    \
      #name, [](type const &s) { return std::array<float, 2>{s.name[0], s.name[1]}; }, \
      [](type &s, std::array<float, 2> const &v) {                                 \
        s.name[0] = v[0];                                                          \
        s.name[1] = v[1];                                                          \
      })

PYBIND11_MODULE(GeneralCode, m) {
  m.doc() = "GeneralCode (fixed-wing) fixed-wing simulator and controllers";

  // ---------------------------------------------------------------- time
  py::class_<ManualTimer>(m, "ManualTimer")
      .def(py::init<>())
      .def("reset_us", &ManualTimer::ResetMicroseconds, py::arg("t_us"))
      .def("advance_us", &ManualTimer::AdvanceMicroSeconds, py::arg("dt_us"))
      .def("micro_seconds", &ManualTimer::GetMicroSeconds)
      .def("seconds", [](ManualTimer const &t) { return t.GetSeconds<double>(); });

  // ---------------------------------------------------------------- constants
  py::class_<Consts::ServoDynamics>(m, "ServoDynamics")
      .def_readwrite("commandDelay", &Consts::ServoDynamics::commandDelay)
      .def_readwrite("slewRate", &Consts::ServoDynamics::slewRate)
      .def_readwrite("timeConstant", &Consts::ServoDynamics::timeConstant)
      .def_readwrite("Kp", &Consts::ServoDynamics::Kp)
      .def_readwrite("active", &Consts::ServoDynamics::active);  // false: ideal (instantaneous) servo

  py::class_<Consts::WingParameters>(m, "WingParameters")
      .def_readwrite("S", &Consts::WingParameters::S)
      .def_readwrite("b", &Consts::WingParameters::b)
      .def_readwrite("AR", &Consts::WingParameters::AR)
      .def_readwrite("c_root", &Consts::WingParameters::c_root)
      .def_readwrite("c_tip", &Consts::WingParameters::c_tip)
      .def_readwrite("taperRatio", &Consts::WingParameters::taperRatio)
      .def_readwrite("c_mean", &Consts::WingParameters::c_mean);

  py::class_<AeroCoeffs>(m, "AerodynamicCoefficients")
      .def_readwrite("CL_0", &AeroCoeffs::CL_0)
      .def_readwrite("CL_alpha", &AeroCoeffs::CL_alpha)
      .def_readwrite("CL_q", &AeroCoeffs::CL_q)
      .ARRAY2_FIELD(AeroCoeffs, AeroCoeffs, CL_delta_aileron)
      .ARRAY2_FIELD(AeroCoeffs, AeroCoeffs, CL_delta_tail)
      .def_readwrite("CD_0", &AeroCoeffs::CD_0)
      .def_readwrite("CD_q", &AeroCoeffs::CD_q)
      .def_readwrite("stallAlpha", &AeroCoeffs::stallAlpha)
      .def_readwrite("stallBlendWidth", &AeroCoeffs::stallBlendWidth)
      .def_readwrite("CL_stall_max", &AeroCoeffs::CL_stall_max)
      .def_readwrite("CD_stall_max", &AeroCoeffs::CD_stall_max)
      .def_readwrite("postStallControlEffectiveness", &AeroCoeffs::postStallControlEffectiveness)
      .def_readwrite("Cm_0", &AeroCoeffs::Cm_0)
      .def_readwrite("Cm_alpha", &AeroCoeffs::Cm_alpha)
      .def_readwrite("Cm_q", &AeroCoeffs::Cm_q)
      .ARRAY2_FIELD(AeroCoeffs, AeroCoeffs, Cm_delta_aileron)
      .ARRAY2_FIELD(AeroCoeffs, AeroCoeffs, Cm_delta_tail)
      .def_readwrite("CY_0", &AeroCoeffs::CY_0)
      .def_readwrite("CY_beta", &AeroCoeffs::CY_beta)
      .def_readwrite("CY_p", &AeroCoeffs::CY_p)
      .def_readwrite("CY_r", &AeroCoeffs::CY_r)
      .ARRAY2_FIELD(AeroCoeffs, AeroCoeffs, CY_delta_aileron)
      .ARRAY2_FIELD(AeroCoeffs, AeroCoeffs, CY_delta_tail)
      .def_readwrite("Cl_0", &AeroCoeffs::Cl_0)
      .def_readwrite("Cl_beta", &AeroCoeffs::Cl_beta)
      .def_readwrite("Cl_p", &AeroCoeffs::Cl_p)
      .def_readwrite("Cl_r", &AeroCoeffs::Cl_r)
      .ARRAY2_FIELD(AeroCoeffs, AeroCoeffs, Cl_delta_aileron)
      .ARRAY2_FIELD(AeroCoeffs, AeroCoeffs, Cl_delta_tail)
      .def_readwrite("Cn_0", &AeroCoeffs::Cn_0)
      .def_readwrite("Cn_beta", &AeroCoeffs::Cn_beta)
      .def_readwrite("Cn_p", &AeroCoeffs::Cn_p)
      .def_readwrite("Cn_r", &AeroCoeffs::Cn_r)
      .ARRAY2_FIELD(AeroCoeffs, AeroCoeffs, Cn_delta_aileron)
      .ARRAY2_FIELD(AeroCoeffs, AeroCoeffs, Cn_delta_tail);

  using FWConsts = Consts::FixedWingControllerConstants;
  py::class_<FWConsts>(m, "FixedWingControllerConstants")
      .def_readwrite("posControl_natFreq_x", &FWConsts::posControl_natFreq_x)
      .def_readwrite("posControl_natFreq_y", &FWConsts::posControl_natFreq_y)
      .def_readwrite("posControl_natFreq_z", &FWConsts::posControl_natFreq_z)
      .def_readwrite("posControl_damping_x", &FWConsts::posControl_damping_x)
      .def_readwrite("posControl_damping_y", &FWConsts::posControl_damping_y)
      .def_readwrite("posControl_damping_z", &FWConsts::posControl_damping_z)
      .def_readwrite("attControl_timeConst_x", &FWConsts::attControl_timeConst_x)
      .def_readwrite("attControl_timeConst_y", &FWConsts::attControl_timeConst_y)
      .def_readwrite("attControl_timeConst_z", &FWConsts::attControl_timeConst_z)
      .def_readwrite("angVelControl_timeConst_x", &FWConsts::angVelControl_timeConst_x)
      .def_readwrite("angVelControl_timeConst_y", &FWConsts::angVelControl_timeConst_y)
      .def_readwrite("angVelControl_timeConst_z", &FWConsts::angVelControl_timeConst_z)
      .def_readwrite("angVelControl_Ki_x", &FWConsts::angVelControl_Ki_x)
      .def_readwrite("angVelControl_Ki_y", &FWConsts::angVelControl_Ki_y)
      .def_readwrite("angVelControl_Ki_z", &FWConsts::angVelControl_Ki_z)
      .def_readwrite("angVelControl_useIntegral", &FWConsts::angVelControl_useIntegral);

  using TecsConsts = Consts::TECSControllerConstants;
  py::class_<TecsConsts>(m, "TECSControllerConstants")
      .def_readwrite("throttle_Kp", &TecsConsts::throttle_Kp)
      .def_readwrite("throttle_Ki", &TecsConsts::throttle_Ki)
      .def_readwrite("pitch_Kp", &TecsConsts::pitch_Kp)
      .def_readwrite("pitch_Ki", &TecsConsts::pitch_Ki)
      .def_readwrite("energyDistributionWeight", &TecsConsts::energyDistributionWeight)
      .def_readwrite("heightRateTimeConst", &TecsConsts::heightRateTimeConst)
      .def_readwrite("maxClimbRateDemand", &TecsConsts::maxClimbRateDemand)
      .def_readwrite("minClimbRateDemand", &TecsConsts::minClimbRateDemand)
      .def_readwrite("maxAirspeedDemandRate", &TecsConsts::maxAirspeedDemandRate)
      .def_readwrite("minCruiseAirspeed", &TecsConsts::minCruiseAirspeed)
      .def_readwrite("maxCruiseAirspeed", &TecsConsts::maxCruiseAirspeed)
      .def_readwrite("minPitchAngle", &TecsConsts::minPitchAngle)
      .def_readwrite("maxPitchAngle", &TecsConsts::maxPitchAngle)
      .def_readwrite("minThrust", &TecsConsts::minThrust)
      .def_readwrite("maxThrust", &TecsConsts::maxThrust)
      .def_readwrite("throttleTrim", &TecsConsts::throttleTrim)
      .def_readwrite("pitchTrim", &TecsConsts::pitchTrim)
      .def_readwrite("throttleIntegratorLimit", &TecsConsts::throttleIntegratorLimit)
      .def_readwrite("pitchIntegratorLimit", &TecsConsts::pitchIntegratorLimit)
      .def_readwrite("loadFactorCompensationGain", &TecsConsts::loadFactorCompensationGain);

  using TecsOut = Onboard::FixedWingTecsController::TecsOutput;
  py::class_<TecsOut>(m, "TecsOutput")
      .def_readonly("thrust", &TecsOut::thrust)            // [N]
      .def_readonly("pitchAngle", &TecsOut::pitchAngle)    // [rad]
      .def_readonly("heightDemandFiltered", &TecsOut::heightDemandFiltered)
      .def_readonly("airspeedDemandFiltered", &TecsOut::airspeedDemandFiltered)
      .def_readonly("speError", &TecsOut::speError)
      .def_readonly("skeError", &TecsOut::skeError)
      .def_readonly("steError", &TecsOut::steError)
      .def_readonly("sebError", &TecsOut::sebError)
      .def_readonly("climbRateDemand", &TecsOut::climbRateDemand)
      .def_readonly("throttleIntegrator", &TecsOut::throttleIntegrator)
      .def_readonly("pitchIntegrator", &TecsOut::pitchIntegrator);

  using LGConsts = Consts::LateralGuidanceConstants;
  py::class_<LGConsts>(m, "LateralGuidanceConstants")
      .def_readwrite("maxBankAngle", &LGConsts::maxBankAngle)
      .def_readwrite("minHeadingSpeed", &LGConsts::minHeadingSpeed);

  // inertia_xx/yy/zz setters also update inertiaMatrix (used onboard), as the reference sim does.
  auto inertiaProp = [](int i) {
    return std::make_pair(
        [i](Consts const &c) { return i == 0 ? c.inertia_xx : (i == 1 ? c.inertia_yy : c.inertia_zz); },
        [i](Consts &c, float v) {
          (i == 0 ? c.inertia_xx : (i == 1 ? c.inertia_yy : c.inertia_zz)) = v;
          c.inertiaMatrix(i, i) = v;
        });
  };
  auto ixx = inertiaProp(0), iyy = inertiaProp(1), izz = inertiaProp(2);

  // propeller thrust/torque falloff with advance ratio (FixedWingController::SetPropellerModel)
  py::class_<Consts::PropAirspeedModel>(m, "PropAirspeedModel")
      .def_readonly("thrustFalloff1", &Consts::PropAirspeedModel::thrustFalloff1)
      .def_readonly("thrustFalloff2", &Consts::PropAirspeedModel::thrustFalloff2)
      .def_readonly("torqueFalloff1", &Consts::PropAirspeedModel::torqueFalloff1)
      .def_readonly("torqueFalloff2", &Consts::PropAirspeedModel::torqueFalloff2)
      .def_readonly("motorBeta", &Consts::PropAirspeedModel::motorBeta);

  py::class_<Consts>(m, "QuadcopterConstants")
      .def(py::init([](unsigned vehicleId) {
             return Consts(Consts::GetVehicleTypeFromID(vehicleId));
           }),
           py::arg("vehicle_id"))
      .def("copy", [](Consts const &c) { return Consts(c); })
      // control surfaces, (aileron R, L) and (tail R, L): normalized deflection in [-1, 1] <-> raw servo cmd
      .def("surface_cmds_from_normalized",
           [](Consts const &c, std::array<float, 2> const &aileron, std::array<float, 2> const &tail) {
             return py::make_tuple(
                 std::array<float, 2>{c.ailerons[0].CmdFromNormalized(aileron[0]),
                                      c.ailerons[1].CmdFromNormalized(aileron[1])},
                 std::array<float, 2>{c.tailSurfaces[0].CmdFromNormalized(tail[0]),
                                      c.tailSurfaces[1].CmdFromNormalized(tail[1])});
           },
           py::arg("aileron"), py::arg("tail"))
      .def("surface_normalized_from_cmds",
           [](Consts const &c, std::array<float, 2> const &aileron, std::array<float, 2> const &tail) {
             return py::make_tuple(
                 std::array<float, 2>{NormalizedFromCmd(c.ailerons[0], aileron[0]),
                                      NormalizedFromCmd(c.ailerons[1], aileron[1])},
                 std::array<float, 2>{NormalizedFromCmd(c.tailSurfaces[0], tail[0]),
                                      NormalizedFromCmd(c.tailSurfaces[1], tail[1])});
           },
           py::arg("aileron_cmds"), py::arg("tail_cmds"))
      // normalized deflection in [-1, 1] (PX4 style, as the mixer outputs) -> angle [rad]: the angle the servo
      // calibration gives for that cmd, so manual (angle) commands deflect exactly like the PX4 mixer's cmds
      .def("surface_angles_from_normalized",
           [](Consts const &c, std::array<float, 2> const &aileron, std::array<float, 2> const &tail) {
             return py::make_tuple(
                 std::array<float, 2>{c.ailerons[0].AngleFromCmd(c.ailerons[0].CmdFromNormalized(aileron[0])),
                                      c.ailerons[1].AngleFromCmd(c.ailerons[1].CmdFromNormalized(aileron[1]))},
                 std::array<float, 2>{c.tailSurfaces[0].AngleFromCmd(c.tailSurfaces[0].CmdFromNormalized(tail[0])),
                                      c.tailSurfaces[1].AngleFromCmd(c.tailSurfaces[1].CmdFromNormalized(tail[1]))});
           },
           py::arg("aileron"), py::arg("tail"))
      .def_readwrite("mass", &Consts::mass)
      .def_property("inertia_xx", ixx.first, ixx.second)
      .def_property("inertia_yy", iyy.first, iyy.second)
      .def_property("inertia_zz", izz.first, izz.second)
      .def_readwrite("dy", &Consts::dy)  // pusher position: dy behind the CG, dz above it [m]
      .def_readwrite("dz", &Consts::dz)
      .def_readwrite("airDensity", &Consts::airDensity)
      .def_readwrite("propellerDiameter", &Consts::propellerDiameter)
      .def_readonly("propAirspeedModel", &Consts::propAirspeedModel)
      .def_readwrite("propellerThrustFromSpeedSqr", &Consts::propellerThrustFromSpeedSqr)
      .def_readwrite("propellerTorqueFromThrust", &Consts::propellerTorqueFromThrust)
      .def_readwrite("motorTimeConst", &Consts::motorTimeConst)
      .def_readwrite("motorInertia", &Consts::motorInertia)
      .def_readwrite("motorMinSpeed", &Consts::motorMinSpeed)
      .def_readwrite("motorMaxSpeed", &Consts::motorMaxSpeed)
      .def_readwrite("linDragCoeffBx", &Consts::linDragCoeffBx)
      .def_readwrite("linDragCoeffBy", &Consts::linDragCoeffBy)
      .def_readwrite("linDragCoeffBz", &Consts::linDragCoeffBz)
      .def_readwrite("aeroRefPointToComOffset_x", &Consts::aeroRefPointToComOffset_x)
      .def_readwrite("aeroRefPointToComOffset_y", &Consts::aeroRefPointToComOffset_y)
      .def_readwrite("aeroRefPointToComOffset_z", &Consts::aeroRefPointToComOffset_z)
      .def_readwrite("posControl_natFreq", &Consts::posControl_natFreq)
      .def_readwrite("posControl_damping", &Consts::posControl_damping)
      .def_readwrite("attControl_timeConst_x", &Consts::attControl_timeConst_x)
      .def_readwrite("attControl_timeConst_y", &Consts::attControl_timeConst_y)
      .def_readwrite("attControl_timeConst_xy", &Consts::attControl_timeConst_xy)
      .def_readwrite("attControl_timeConst_z", &Consts::attControl_timeConst_z)
      .def_readwrite("attControl_integralGain", &Consts::attControl_integralGain)
      .def_readwrite("attControl_integralLimit_x", &Consts::attControl_integralLimit_x)
      .def_readwrite("attControl_integralLimit_y", &Consts::attControl_integralLimit_y)
      .def_readwrite("attControl_integralLimit_z", &Consts::attControl_integralLimit_z)
      .def_readwrite("aileronServoDynamics", &Consts::aileronServoDynamics)
      .def_readwrite("tailServoDynamics", &Consts::tailServoDynamics)
      .def_readwrite("maxThrustPerPropeller", &Consts::maxThrustPerPropeller)
      .def_readwrite("stabilizeMaxRoll", &Consts::stabilizeMaxRoll)
      .def_readwrite("stabilizeMaxPitch", &Consts::stabilizeMaxPitch)
      .def_readwrite("stabilizeMaxYawRate", &Consts::stabilizeMaxYawRate)
      .def_readwrite("fixedWingControlConsts", &Consts::fixedWingControlConsts)
      .def_readwrite("lateralGuidanceConsts", &Consts::lateralGuidanceConsts)
      .def_readwrite("tecsControlConsts", &Consts::tecsControlConsts)
      .def_readwrite("wingParams", &Consts::wingParams)
      .def_readwrite("aeroCoeffs", &Consts::aeroCoeffs)
      .def_readwrite("simAeroCoeffs", &Consts::simAeroCoeffs);

  // the vehicle constants' air density (the same for every vehicle type)
  m.attr("AIR_DENSITY") = Consts(Consts::GetVehicleTypeFromID(130)).airDensity;

  // ---------------------------------------------------------------- aero model
  py::class_<Offboard::LinearAerodynamicModel>(m, "LinearAerodynamicModel")
      .def(py::init([](double mass, double airDensity, Consts::WingParameters const &wing,
                       AeroCoeffs const &coeffs, Eigen::Vector3d const &aeroRefPointToComOffset) {
             return Offboard::LinearAerodynamicModel(mass, airDensity, wing, coeffs,
                                                     V(aeroRefPointToComOffset));
           }),
           py::arg("mass"), py::arg("air_density"), py::arg("wing_params"), py::arg("coeffs"),
           py::arg("aero_ref_point_to_com_offset"));

  // ---------------------------------------------------------------- radio
  py::class_<RawMessage>(m, "RadioMessage");
  m.attr("FLAG_DISABLE_ONBOARD_STATE_SAFETY_CHECKS") =
      int(RadioTypes::ReservedFlags::disableOnboardStateSafetyChecks);
  // forward thrust (mass-normalized) + body rates from an offboard attitude loop -> FS_FIXED_WING_RATES_CONTROL
  m.def("make_fixed_wing_rates_command",
        [](int flags, float forwardThrust, Eigen::Vector3d const &angVel) {
          RawMessage msg;
          RadioTypes::RadioMessageDecoded::CreateFixedWingRatesCommand(
              uint8_t(flags), forwardThrust,
              Vec3f(float(angVel.x()), float(angVel.y()), float(angVel.z())), msg.raw);
          return msg;
        },
        py::arg("flags"), py::arg("forward_thrust"), py::arg("ang_vel"));
  // direct actuator command (FS_FIXED_WING_SPEEDS_CONTROL): pusher speed [rad/s] and servo values ordered
  // (aileron R, aileron L, tail R, tail L). With FLAG_SPEEDS_RAW_SERVO_CMDS these are raw servo commands,
  // otherwise angles [rad].
  m.attr("FLAG_SPEEDS_RAW_SERVO_CMDS") = int(RadioTypes::RadioMessageDecoded::SPEEDS_FLAG_RAW_SERVO_CMDS);
  m.def("make_speeds_command",
        [](int flags, float motorSpeed, std::array<float, 4> const &servos) {
          RawMessage msg;
          RadioTypes::RadioMessageDecoded::CreateFixedWingSpeedsCommand(uint8_t(flags), motorSpeed, servos.data(),
                                                                        0, msg.raw);
          return msg;
        },
        py::arg("flags"), py::arg("motor_speed"), py::arg("servos"));
  // pusher thrust [N] + control surface angles [rad] -> FS_FIXED_WING_MANUAL_CONTROL: the onboard mixer turns
  // thrust into prop speed (airspeed-corrected prop model) and the angles into servo cmds through the vehicle's
  // calibration
  m.def("make_fixed_wing_manual_command",
        [](int flags, float motorThrust, std::array<float, 2> const &aileronAngles,
           std::array<float, 2> const &tailAngles) {
          RawMessage msg;
          RadioTypes::RadioMessageDecoded::CreateFixedWingManualCommand(uint8_t(flags), motorThrust,
                                                                       aileronAngles.data(), tailAngles.data(),
                                                                       msg.raw);
          return msg;
        },
        py::arg("flags"), py::arg("motor_thrust"), py::arg("aileron_angles"), py::arg("tail_angles"));
  // attitude setpoint + total thrust [N] -> onboard attitude/rate loops (FS_FIXED_WING_ATTITUDE_CONTROL): the PX4
  // chain, or with FLAG_ATTITUDE_CUSTOM_CONTROLLER the custom FixedWingAttitudeController chain
  m.attr("FLAG_ATTITUDE_CUSTOM_CONTROLLER") =
      int(RadioTypes::RadioMessageDecoded::ATTITUDE_FLAG_CUSTOM_CONTROLLER);
  m.def("make_attitude_command",
        [](int flags, float thrust, Eigen::Vector4d const &att) {
          RawMessage msg;
          Rotationd const q = Q(att);
          float const desAtt[4] = {float(q[0]), float(q[1]), float(q[2]), float(q[3])};
          RadioTypes::RadioMessageDecoded::CreateFixedWingAttitudeCommand(uint8_t(flags), thrust,
                                                                         desAtt, msg.raw);
          return msg;
        },
        py::arg("flags"), py::arg("thrust"), py::arg("att"));

  // ---------------------------------------------------------------- vehicle (physics + onboard logic)
  // GeneralCode's FixedWing_T (FixedWing = FixedWing_T<FixedWingLogic>): one fixed pusher (motor 0, thrust along
  // body x), flown by FixedWingLogic; used for the Strix Stratosurfer (vehicle 130). Drive it like GeneralCode's sim
  // does: make_fixed_wing_manual_command (pusher thrust [N] -> prop speed onboard) or make_attitude_command.
  py::class_<Simulation::FixedWing>(m, "FixedWing")
      .def(py::init([](ManualTimer *timer, double mass, Eigen::Vector3d const &inertiaDiag,
                       Eigen::Vector3d const &motorPosition, double motorMinSpeed, double motorMaxSpeed,
                       double propThrustFromSpeedSqr, double propTorqueFromSpeedSqr, double motorTimeConst,
                       double motorInertia, Offboard::LinearAerodynamicModel const &aeroModel, unsigned vehicleId,
                       double onboardLogicPeriod) {
             Eigen::Matrix<double, 3, 3> inertia = inertiaDiag.asDiagonal();
             return new Simulation::FixedWing(timer, mass, inertia, V(motorPosition), motorMinSpeed, motorMaxSpeed,
                                              propThrustFromSpeedSqr, propTorqueFromSpeedSqr, motorTimeConst,
                                              motorInertia, aeroModel, uint8_t(vehicleId),
                                              Consts::GetVehicleTypeFromID(vehicleId), onboardLogicPeriod);
           }),
           py::arg("timer"), py::arg("mass"), py::arg("inertia_diag"), py::arg("motor_position"),
           py::arg("motor_min_speed"), py::arg("motor_max_speed"), py::arg("prop_thrust_from_speed_sqr"),
           py::arg("prop_torque_from_speed_sqr"), py::arg("motor_time_const"), py::arg("motor_inertia"),
           py::arg("aero_model"), py::arg("vehicle_id"), py::arg("onboard_logic_period"),
           py::keep_alive<1, 2>())  // the vehicle keeps a pointer to the timer
      .def("run", &Simulation::FixedWing::Run)
      .def("position", [](Simulation::FixedWing const &t) { return E(t.GetPosition()); })
      .def("velocity", [](Simulation::FixedWing const &t) { return E(t.GetVelocity()); })
      .def("attitude", [](Simulation::FixedWing const &t) { return Q(t.GetAttitude()); })
      .def("euler_ypr", [](Simulation::FixedWing const &t) { return E(t.GetAttitude().ToEulerYPR()); })
      .def("angular_velocity", [](Simulation::FixedWing const &t) { return E(t.GetAngularVelocity()); })
      .def("set_position", [](Simulation::FixedWing &t, Eigen::Vector3d const &v) { t.SetPosition(V(v)); })
      .def("set_velocity",
           [](Simulation::FixedWing &t, Eigen::Vector3d const &v) { t.SimulationObject6DOF::SetVelocity(V(v)); })
      .def("set_attitude", [](Simulation::FixedWing &t, Eigen::Vector4d const &q) { t.SetAttitude(Q(q)); })
      .def("set_angular_velocity", [](Simulation::FixedWing &t, Eigen::Vector3d const &v) {
        t.SimulationObject6DOF::SetAngularVelocity(V(v));
      })
      .def("set_kf_position", [](Simulation::FixedWing &t, Eigen::Vector3d const &v) { t.SetKFPosition(V(v)); })
      .def("set_kf_velocity", [](Simulation::FixedWing &t, Eigen::Vector3d const &v) { t.SetKFVelocity(V(v)); })
      .def("set_kf_attitude", [](Simulation::FixedWing &t, Eigen::Vector4d const &q) { t.SetKFAttitude(Q(q)); })
      .def("set_kf_angular_velocity",
           [](Simulation::FixedWing &t, Eigen::Vector3d const &v) { t.SetKFAngularVelocity(V(v)); })
      .def("set_command_radio_msg", &Simulation::FixedWing::SetCommandRadioMsg, py::arg("msg"))
      .def("set_wind", [](Simulation::FixedWing &t, Eigen::Vector3d const &v) { t.SetWindVector(V(v)); })
      .def("set_external_force", [](Simulation::FixedWing &t, Eigen::Vector3d const &v) { t.SetExternalForce(V(v)); })
      // pusher force in the body frame [N] (plus any external force, zero unless set)
      .def("motor_force", [](Simulation::FixedWing const &t) { return E(t.GetMotorForce()); })
      .def("aileron_angles", [](Simulation::FixedWing const &t) {  // actual (R, L) [rad]
        return Eigen::Vector2d(t.GetSimAileronAngle(0), t.GetSimAileronAngle(1));
      })
      .def("tail_angles", [](Simulation::FixedWing const &t) {  // actual (elevator, rudder) [rad]
        return Eigen::Vector2d(t.GetSimTailSurfaceAngle(0), t.GetSimTailSurfaceAngle(1));
      })
      // Vehicle telemetry as the lab's offboard code receives it (FixedWingLoiterSimulation: encode, decode,
      // CallbackTelemetry): accel = onboard low-passed accelerometer (body proper acc), velocity/attitude =
      // onboard KF, omega = pusher ESC RPM in rad/s.
      .def("telemetry", [](Simulation::FixedWing &t) {
        TelemetryPacket::esp_fixed_wing_data_packet_t raw;
        TelemetryPacket::FixedWingTelemetryPacket tel;
        t.GetFixedWingTelemetryDataPacket(raw);
        TelemetryPacket::DecodeFixedWingTelemetryPacket(raw, tel);
        Rotationd const att = Rotationd(Rotationf::FromVectorPartOfQuaternion(
            Vec3f(tel.attitude[0], tel.attitude[1], tel.attitude[2])));
        py::dict d;
        d["accel"] = Eigen::Vector3d(tel.accel[0], tel.accel[1], tel.accel[2]);
        d["gyro"] = Eigen::Vector3d(tel.gyro[0], tel.gyro[1], tel.gyro[2]);
        d["position"] = Eigen::Vector3d(tel.position[0], tel.position[1], tel.position[2]);
        d["velocity"] = Eigen::Vector3d(tel.velocity[0], tel.velocity[1], tel.velocity[2]);
        d["attitude"] = Q(att);
        d["omega"] = tel.esc_rpm * 2.0 * M_PI / 60.0;
        return d;
      });

  // ---------------------------------------------------------------- turbulence
  // Standalone Dryden model, so each vehicle can be seeded on its own: the one inside FixedWing always
  // seeds its RNG with 0. Outputs are in the Dryden convention; FixedWing_T::Run maps them to the body
  // frame as (x, -y, -z).
  using Dryden = Simulation::DrydenTurbulenceModel;
  py::enum_<Dryden::Intensity>(m, "TurbulenceIntensity")
      .value("LIGHT", Dryden::LIGHT)
      .value("MODERATE", Dryden::MODERATE)
      .value("SEVERE", Dryden::SEVERE);

  py::class_<Dryden>(m, "DrydenTurbulenceModel")
      .def(py::init<double, double, double, Dryden::Intensity>(), py::arg("wingspan"), py::arg("altitude"),
           py::arg("airspeed"), py::arg("intensity"))
      .def("seed", &Dryden::Seed, py::arg("seed"))
      .def("reset", &Dryden::Reset)
      .def("simulate", &Dryden::Simulate, py::arg("dt"))
      .def("linear_velocity", [](Dryden const &d) { return E(d.GetLinearVelocity()); })
      .def("angular_velocity", [](Dryden const &d) { return E(d.GetAngularVelocity()); });

  // ---------------------------------------------------------------- offboard controller
  // Generic multirotor position/attitude controller: returns (cmd_ang_vel, cmd_thrust). No fixed-wing flight mode
  // takes its output (FixedWingLogic idles on externalRatesCmd); kept for reference.
  py::class_<Offboard::QuadcopterController>(m, "QuadcopterController")
      .def(py::init<>())
      .def("set_parameters", &Offboard::QuadcopterController::SetParameters,
           py::arg("pos_nat_freq"), py::arg("pos_damping"), py::arg("att_time_const_xy"),
           py::arg("att_time_const_z"))
      .def("run",
           [](Offboard::QuadcopterController const &c, Eigen::Vector3d const &pos,
              Eigen::Vector3d const &vel, Eigen::Vector4d const &att, Eigen::Vector3d const &desPos,
              Eigen::Vector3d const &desVel, Eigen::Vector3d const &desAcc, double desYaw) {
             Vec3d angVel(0, 0, 0);
             double thrust = 0;
             c.Run(V(pos), V(vel), Q(att), V(desPos), V(desVel), V(desAcc), desYaw, angVel, thrust);
             return py::make_tuple(E(angVel), thrust);
           },
           py::arg("pos"), py::arg("vel"), py::arg("att"), py::arg("des_pos"), py::arg("des_vel"),
           py::arg("des_acc"), py::arg("des_yaw"));

  // ---------------------------------------------------------------- flight condition solver
  using FCS = Offboard::CoordinatedFlightConditionSolver;
  py::enum_<FCS::SolveStatus>(m, "SolveStatus")
      .value("OK", FCS::SOLVE_OK)                  // exact solution inside the AoA limits
      .value("NO_BRACKET", FCS::SOLVE_NO_BRACKET)  // not achievable inside the AoA limits, best effort
      .value("DEGENERATE", FCS::SOLVE_DEGENERATE)  // airspeed ~0: identity attitude, zero thrust
      .export_values();

  py::class_<FCS::FlightCondition>(m, "FlightCondition")
      .def_property_readonly("att", [](FCS::FlightCondition const &f) { return Q(f.desAtt); })  // (w,x,y,z)
      .def_readonly("alpha", &FCS::FlightCondition::alpha)  // angle of attack [rad]
      .def_readonly("T", &FCS::FlightCondition::T)          // thrust
      .def_readonly("have_bracket", &FCS::FlightCondition::have_bracket)
      .def_readonly("status", &FCS::FlightCondition::status);

  // Attitude + thrust for a given air-relative velocity and required proper acceleration (incl. the
  // +9.81 z gravity offset, as FixedWingController passes it).
  py::class_<FCS>(m, "CoordinatedFlightConditionSolver")
      .def(py::init<Offboard::LinearAerodynamicModel>(), py::arg("aero_model"))
      .def("solve",
           [](FCS const &s, Eigen::Vector3d const &airVel, Eigen::Vector3d const &properAcc) {
             return s.SolveFlightConditionSolver(V(airVel), V(properAcc));
           },
           py::arg("air_velocity"), py::arg("proper_acc"))
      .def("T_par", &FCS::GetTpar)
      .def("T_perp", &FCS::GetTperp);

  // ---------------------------------------------------------------- forward flight (offboard)
  using FWC = Offboard::FixedWingController;
  py::class_<FWC>(m, "FixedWingController")
      .def(py::init<Offboard::LinearAerodynamicModel>(), py::arg("aero_model"))
      .def("set_parameters", &FWC::SetParameters,
           py::arg("pos_nat_freq_x"), py::arg("pos_nat_freq_y"), py::arg("pos_nat_freq_z"),
           py::arg("pos_damping_x"), py::arg("pos_damping_y"), py::arg("pos_damping_z"),
           py::arg("att_time_const_x"), py::arg("att_time_const_y"), py::arg("att_time_const_z"))
      .def("set_lateral_guidance_parameters", &FWC::SetLateralGuidanceParameters,
           py::arg("max_bank_angle"), py::arg("min_heading_speed"))
      .def("set_tecs_parameters", &FWC::SetTecsParameters,
           py::arg("throttle_Kp"), py::arg("throttle_Ki"), py::arg("pitch_Kp"), py::arg("pitch_Ki"),
           py::arg("energy_distribution_weight"), py::arg("height_rate_time_const"),
           py::arg("max_climb_rate_demand"), py::arg("min_climb_rate_demand"),
           py::arg("max_airspeed_demand_rate"), py::arg("min_pitch_angle"), py::arg("max_pitch_angle"),
           py::arg("min_thrust"), py::arg("max_thrust"), py::arg("throttle_trim"), py::arg("pitch_trim"),
           py::arg("throttle_integrator_limit"), py::arg("pitch_integrator_limit"),
           py::arg("load_factor_compensation_gain"))
      .def("reset_tecs", &FWC::ResetTecs)
      .def("set_tecs_max_thrust", &FWC::SetTecsMaxThrust, py::arg("max_thrust"))
      .def("tecs_max_thrust", &FWC::GetTecsMaxThrust)
      // INDI residual correction for the flight condition solver (run_attitude_setpoint, run). Not calling
      // set_indi_filter leaves the constructor's SetIndiFilter(0, 1): the correction stays zero (plain NDI).
      .def("set_indi_filter", &FWC::SetIndiFilter, py::arg("sampling_period"), py::arg("time_const"))
      .def("set_propeller_model", &FWC::SetPropellerModel,
           py::arg("thrust_from_speed_sqr"), py::arg("diameter"), py::arg("thrust_falloff1"),
           py::arg("thrust_falloff2"))
      // pusher thrust [N] from its measured speed [rad/s], with the advance-ratio falloff
      .def("propeller_thrust",
           [](FWC const &c, double omega, Eigen::Vector3d const &vel, Eigen::Vector4d const &att,
              Eigen::Vector3d const &groundWind) { return c.GetPropellerThrust(omega, V(vel), Q(att), V(groundWind)); },
           py::arg("omega"), py::arg("vel"), py::arg("att"), py::arg("ground_wind"))
      .def("update_indi_correction",
           [](FWC const &c, Eigen::Vector3d const &accMeas_b, Eigen::Vector3d const &vel, Eigen::Vector4d const &att,
              Eigen::Vector3d const &groundWind,
              double thrust) { c.UpdateIndiCorrection(V(accMeas_b), V(vel), Q(att), V(groundWind), thrust); },
           py::arg("acc_meas_b"), py::arg("vel"), py::arg("att"), py::arg("ground_wind"), py::arg("thrust"))
      // filtered residual [m/s^2] in the wind frame: (along airspeed, lateral, lift direction)
      .def("indi_correction", [](FWC const &c) { return E(c.GetIndiCorrection()); })
      // TECS (energy loops for thrust/pitch + lateral guidance for bank) + offboard attitude loop:
      // returns (cmd_ang_vel, cmd_forward_thrust). dt is the TECS integration step.
      .def("run_tecs",
           [](FWC const &c, Eigen::Vector3d const &pos, Eigen::Vector3d const &vel, Eigen::Vector4d const &att,
              Eigen::Vector3d const &desPos, Eigen::Vector3d const &desVel, Eigen::Vector3d const &desAcc,
              Eigen::Vector3d const &groundWind, double dt) {
             Vec3d angVel(0, 0, 0);
             double forwardThrust = 0;
             c.RunTecs(V(pos), V(vel), Q(att), V(desPos), V(desVel), V(desAcc), V(groundWind), angVel,
                       forwardThrust, float(dt));
             return py::make_tuple(E(angVel), forwardThrust);
           },
           py::arg("pos"), py::arg("vel"), py::arg("att"), py::arg("des_pos"), py::arg("des_vel"),
           py::arg("des_acc"), py::arg("ground_wind"), py::arg("dt"))
      // TECS without the attitude loop: returns (att_setpoint (w,x,y,z), thrust [N]) -> make_attitude_command
      .def("run_tecs_attitude_setpoint",
           [](FWC const &c, Eigen::Vector3d const &pos, Eigen::Vector3d const &vel, Eigen::Vector4d const &att,
              Eigen::Vector3d const &desPos, Eigen::Vector3d const &desVel, Eigen::Vector3d const &desAcc,
              Eigen::Vector3d const &groundWind, double dt) {
             Rotationd desAtt;
             double thrust = 0;
             c.RunTecsAttitudeSetpoint(V(pos), V(vel), Q(att), V(desPos), V(desVel), V(desAcc),
                                       V(groundWind), desAtt, thrust, float(dt));
             return py::make_tuple(Q(desAtt), thrust);
           },
           py::arg("pos"), py::arg("vel"), py::arg("att"), py::arg("des_pos"), py::arg("des_vel"),
           py::arg("des_acc"), py::arg("ground_wind"), py::arg("dt"))
      .def("tecs_output", &FWC::GetTecsOutput)
      .def("tecs_cmd_bank_angle", &FWC::GetTecsCmdBankAngle)
      .def("tecs_cmd_yaw_angle", &FWC::GetTecsCmdYawAngle)
      .def("set_min_max_acceleration", &FWC::SetMinMaxAcceleration,
           py::arg("min_vertical_proper_acc"), py::arg("max_proper_acc"), py::arg("min_proper_acc") = -1.0)
      // Position control + flight condition solver, no attitude loop (the attitude loop runs onboard):
      // returns (att_setpoint (w,x,y,z), thrust [N], status) -> make_attitude_command
      .def("run_attitude_setpoint",
           [](FWC const &c, Eigen::Vector3d const &pos, Eigen::Vector3d const &vel, Eigen::Vector3d const &desPos,
              Eigen::Vector3d const &desVel, Eigen::Vector3d const &desAcc, Eigen::Vector3d const &groundWind) {
             Rotationd desAtt;
             double thrust = 0;
             auto const status = c.RunAttitudeSetpoint(V(pos), V(vel), V(desPos), V(desVel), V(desAcc),
                                                       V(groundWind), desAtt, thrust);
             return py::make_tuple(Q(desAtt), thrust, status);
           },
           py::arg("pos"), py::arg("vel"), py::arg("des_pos"), py::arg("des_vel"), py::arg("des_acc"),
           py::arg("ground_wind"))
      // Flight condition solver + offboard attitude loop from a commanded proper acceleration:
      // returns (cmd_ang_vel, cmd_forward_thrust)
      .def("run_accel",
           [](FWC const &c, Eigen::Vector3d const &cmdProperAcc, Eigen::Vector3d const &vel,
              Eigen::Vector4d const &att, Eigen::Vector3d const &groundWind) {
             Vec3d angVel(0, 0, 0);
             double forwardThrust = 0;
             c.RunAccel(Vf(cmdProperAcc), V(vel), Q(att), V(groundWind), angVel, forwardThrust);
             return py::make_tuple(E(angVel), forwardThrust);
           },
           py::arg("cmd_proper_acc"), py::arg("vel"), py::arg("att"), py::arg("ground_wind"))
      // Offboard attitude loop only (fixed-wing law, scheduled on airspeed [m/s]):
      // returns (cmd_ang_vel, cmd_forward_thrust)
      .def("run_attitude",
           [](FWC const &c, double thrust, Eigen::Vector4d const &desAtt, Eigen::Vector4d const &att,
              double airspeed) {
             Vec3d angVel(0, 0, 0);
             double forwardThrust = 0;
             c.RunAttitude(thrust, Q(desAtt), Q(att), float(airspeed), angVel, forwardThrust);
             return py::make_tuple(E(angVel), forwardThrust);
           },
           py::arg("thrust"), py::arg("des_att"), py::arg("att"), py::arg("airspeed"))
      // internals of the last run (for logging)
      .def("flight_condition", &FWC::GetFlightCondition)
      .def("cmd_acc", [](FWC const &c) { return E(c.GetCmdAcc()); })
      .def("cmd_proper_acc", [](FWC const &c) { return E(c.GetCmdProperAcc()); })
      .def("cmd_att_yawed", [](FWC const &c) { return E(c.GetCmdAttYawed()); })
      .def("feedback", [](FWC const &c) { return E(c.GetFeedback()); })
      .def("cmd_alpha", &FWC::GetCmdAlpha)
      .def("cmd_thrust", &FWC::GetCmdThrust)
      .def("solver_T_par", &FWC::GetFlightConditionSolverTpar)
      .def("solver_T_perp", &FWC::GetFlightConditionSolverTperp)
      // Full chain incl. offboard attitude loop: returns (cmd_ang_vel, cmd_forward_thrust)
      .def("run",
           [](FWC const &c, Eigen::Vector3d const &pos, Eigen::Vector3d const &vel, Eigen::Vector4d const &att,
              Eigen::Vector3d const &desPos, Eigen::Vector3d const &desVel, Eigen::Vector3d const &desAcc,
              Eigen::Vector3d const &groundWind) {
             Vec3d angVel(0, 0, 0);
             double forwardThrust = 0;
             c.Run(V(pos), V(vel), Q(att), V(desPos), V(desVel), V(desAcc), V(groundWind), angVel, forwardThrust);
             return py::make_tuple(E(angVel), forwardThrust);
           },
           py::arg("pos"), py::arg("vel"), py::arg("att"), py::arg("des_pos"), py::arg("des_vel"),
           py::arg("des_acc"), py::arg("ground_wind"));

  // ---------------------------------------------------------------- PX4 fixed-wing controllers (onboard)
  // The same classes FixedWingLogic runs in FS_FIXED_WING_ATTITUDE_CONTROL; exposed standalone so an
  // environment can evaluate them (e.g. as a reference/expert) outside the onboard logic.
  py::class_<Onboard::PX4FixedWingAttitudeController>(m, "PX4FixedWingAttitudeController")
      .def(py::init<>())
      .def("set_parameters", &Onboard::PX4FixedWingAttitudeController::SetParameters,
           py::arg("time_const_x"), py::arg("time_const_y"))
      .def("time_constants",
           [](Onboard::PX4FixedWingAttitudeController const &c) { return Ef(c.GetTimeConstants()); })
      .def("desired_angular_velocity",
           [](Onboard::PX4FixedWingAttitudeController const &c, Eigen::Vector4d const &desAtt,
              Eigen::Vector4d const &estAtt, double trueAirspeed, double cmdYawRate) {
             return Ef(c.GetDesiredAngularVelocity(Qf(desAtt), Qf(estAtt), float(trueAirspeed),
                                                   float(cmdYawRate)));
           },
           py::arg("des_att"), py::arg("est_att"), py::arg("true_airspeed"), py::arg("cmd_yaw_rate") = 0.0);

  py::class_<Onboard::PX4FixedWingAngularVelocityController>(m, "PX4FixedWingAngularVelocityController")
      .def(py::init<>())
      .def("set_parameters",
           [](Onboard::PX4FixedWingAngularVelocityController &c, Eigen::Vector3d const &Kp,
              Eigen::Vector3d const &Ki, Eigen::Vector3d const &Kff, Eigen::Vector3d const &integralLimit,
              double trimAirspeed) {
             c.SetParameters(Vf(Kp), Vf(Ki), Vf(Kff), Vf(integralLimit), float(trimAirspeed));
           },
           py::arg("Kp"), py::arg("Ki"), py::arg("Kff"), py::arg("integral_limit"), py::arg("trim_airspeed"))
      .def("set_trim_airspeed", &Onboard::PX4FixedWingAngularVelocityController::SetTrimAirspeed,
           py::arg("trim_airspeed"))
      .def("reset_integral", &Onboard::PX4FixedWingAngularVelocityController::ResetIntegral)
      // normalized pseudo-torques in [-1, 1] (roll, pitch, yaw)
      .def("desired_normalized_torques",
           [](Onboard::PX4FixedWingAngularVelocityController &c, Eigen::Vector3d const &desAngVel,
              Eigen::Vector3d const &estAngVel, double trueAirspeed, double dt) {
             return Ef(c.GetDesiredNormalizedTorques(Vf(desAngVel), Vf(estAngVel), float(trueAirspeed),
                                                     float(dt)));
           },
           py::arg("des_ang_vel"), py::arg("est_ang_vel"), py::arg("true_airspeed"), py::arg("dt"));

  // ---------------------------------------------------------------- mixer
  // The mixer FixedWingLogic runs, set up from the same constants (FixedWingLogic::Initialise), so an environment
  // can turn normalized torques into servo commands and pusher thrust into prop speed.
  using Mixer = Onboard::FixedWingMixer;
  py::class_<Mixer>(m, "FixedWingMixer")
      .def(py::init([](Consts const &c) {
             Mixer mixer;
             mixer.SetParameters(c.dz, c.propellerThrustFromSpeedSqr, c.maxThrustPerPropeller,
                                 c.minThrustPerPropeller, c.tailType, c.ailerons, c.tailSurfaces, c.aeroCoeffs,
                                 c.wingParams);
             mixer.SetAirspeedModel(c.propellerDiameter, c.propAirspeedModel);
             return mixer;
           }),
           py::arg("consts"))
      // normalized torques in [-1, 1] -> (aileron cmds (R, L), tail cmds), raw servo commands
      .def("px4_control_surface_cmds",
           [](Mixer const &c, Eigen::Vector3d const &normalizedTorque) {
             std::array<float, 2> aileron, tail;
             c.GetPX4ControlSurfaceCmds(Vf(normalizedTorque), aileron.data(), tail.data());
             return py::make_tuple(aileron, tail);
           },
           py::arg("normalized_torque"))
      // pusher thrust [N] -> prop speed [rad/s], with the airspeed-dependent prop model
      .def("propeller_speed_from_thrust",
           [](Mixer const &c, double thrust, Eigen::Vector3d const &airspeedBody) {
             float const t[Mixer::NUM_MOTORS] = {float(thrust)};
             float speed[Mixer::NUM_MOTORS];
             c.PropellerSpeedsFromThrust(t, speed, Vf(airspeedBody));
             return double(speed[0]);
           },
           py::arg("thrust"), py::arg("airspeed_b"));
}
