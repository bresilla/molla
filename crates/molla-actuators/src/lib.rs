//! Actuators: MuJoCo general actuators on the CPU, their GPU bank, and neural
//! controllers that write the bank's controls.

#[cfg(feature = "gpu")]
mod bank_gpu;
#[cfg(feature = "gpu")]
pub mod controller_neural_lstm;
#[cfg(feature = "gpu")]
pub mod controller_neural_mlp;
pub mod muscle;

#[cfg(feature = "gpu")]
pub use bank_gpu::GpuActuatorBank;
#[cfg(feature = "gpu")]
pub use controller_neural_lstm::{
    ControllerNeuralLstm, ControllerNeuralLstmConfig, LstmWeightDims, LstmWeights,
};
#[cfg(feature = "gpu")]
pub use controller_neural_mlp::{ControllerNeuralMlp, ControllerNeuralMlpConfig, MlpWeights};
pub use molla_sim::actuator::{
    ActuatorBias, ActuatorDynamics, ActuatorGain, ActuatorLimit, ActuatorState,
    ActuatorTransmission, AdhesionActuator, GeneralActuator, GeneralActuatorBank, MuscleCurve,
    Transmission, actuator_transmission, evaluate_actuators,
};
pub use muscle::{
    DEFAULT_TAU_ACTIVATION, DEFAULT_TENDON_STIFFNESS_RATIO, Muscle, MuscleConfig, force_length,
    force_velocity, tendon_force, update_muscle_activation,
};
