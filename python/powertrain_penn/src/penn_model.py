"""Multi-head neural network for the powertrain PENN.

Correlation analysis divides the state into seven input groups. The network
returns seven correction parameters consumed by the physical model. The
architecture retains the ranges and main layer widths of ``DL_main_11.py``.
"""

from __future__ import annotations

import random
import os
import tempfile
import zipfile
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers, regularizers


class AuxTanhScale(layers.Layer):
    """Constrain the auxiliary-power head to ``[-pmax_kW, pmax_kW]``.

    Register this layer in ``custom_objects`` when loading a saved model.
    """

    def __init__(self, pmax_kW=50.0, **kwargs):
        super().__init__(**kwargs)
        self.pmax_kW = float(pmax_kW)

    def call(self, inputs):
        return self.pmax_kW * tf.math.tanh(inputs)

    def get_config(self):
        config = super().get_config()
        config.update({"pmax_kW": self.pmax_kW})
        return config


class SigmoidRange(layers.Layer):
    """Map an unconstrained scalar to the physical range [lower, upper]."""

    def __init__(self, lower, upper, **kwargs):
        super().__init__(**kwargs)
        self.lower = float(lower)
        self.upper = float(upper)

    def call(self, inputs):
        return self.lower + (self.upper - self.lower) * tf.math.sigmoid(inputs)

    def get_config(self):
        config = super().get_config()
        config.update({"lower": self.lower, "upper": self.upper})
        return config


CUSTOM_OBJECTS = {
    "AuxTanhScale": AuxTanhScale,
    "SigmoidRange": SigmoidRange,
}


def set_seed(seed: int = 40) -> None:
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"


def _dense_head(inputs, name: str):
    """Build the MLP shared structurally by all seven parameter heads."""
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name=f"{name}_dense_1")(inputs)
    x = layers.Dropout(0.3, name=f"{name}_drop_1")(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name=f"{name}_dense_2")(x)
    x = layers.Dropout(0.3, name=f"{name}_drop_2")(x)
    x = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name=f"{name}_dense_3")(x)
    return layers.Dense(1, activation=None, name=f"{name}_raw")(x)


def build_powertrain_parameter_nn_multihead() -> Model:
    """Build the parameter-correction network for the powertrain PENN.

    The output shape is ``(batch, 7)`` with columns:
    Eff_Correct_F, Eff_Correct_R, Machine_EFF, beta,
    Cp_Correct_F, Cp_Correct_R, and Aux_Pack_extra_kW.
    """
    F_in = layers.Input(shape=(6,), name="FD_in")
    R_in = layers.Input(shape=(6,), name="RD_in")
    Machine_EFF_in = layers.Input(shape=(7,), name="Machine_EFF_in")
    beta_in = layers.Input(shape=(7,), name="beta_in")
    Cp_F_in = layers.Input(shape=(6,), name="Cp_F_in")
    Cp_R_in = layers.Input(shape=(6,), name="Cp_R_in")
    Aux_in = layers.Input(shape=(8,), name="Aux_in")

    raw_F = _dense_head(F_in, "front_eff")
    raw_R = _dense_head(R_in, "rear_eff")
    raw_Machine = _dense_head(Machine_EFF_in, "machine_eff")
    raw_beta = _dense_head(beta_in, "beta")
    raw_Cp_F = _dense_head(Cp_F_in, "cp_front")
    raw_Cp_R = _dense_head(Cp_R_in, "cp_rear")
    raw_Aux = _dense_head(Aux_in, "aux")

    Eff_Correct_F = SigmoidRange(0.01, 1.03, name="Eff_Correct_F")(raw_F)
    Eff_Correct_R = SigmoidRange(0.01, 1.03, name="Eff_Correct_R")(raw_R)
    Machine_EFF = SigmoidRange(0.2, 1.036, name="Machine_EFF")(raw_Machine)
    beta = SigmoidRange(0.1, 0.99, name="beta_correct")(raw_beta)
    Cp_Correct_F = SigmoidRange(0.1, 1.05, name="Cp_Correct_F")(raw_Cp_F)
    Cp_Correct_R = SigmoidRange(0.1, 1.05, name="Cp_Correct_R")(raw_Cp_R)
    Aux_Pack_extra_kW = AuxTanhScale(50.0, name="Aux_Pack_extra_kW")(raw_Aux)

    params = layers.Concatenate(axis=-1, name="params_correct")([
        Eff_Correct_F,
        Eff_Correct_R,
        Machine_EFF,
        beta,
        Cp_Correct_F,
        Cp_Correct_R,
        Aux_Pack_extra_kW,
    ])

    return Model(
        inputs=[F_in, R_in, Machine_EFF_in, beta_in, Cp_F_in, Cp_R_in, Aux_in],
        outputs=params,
        name="powertrain_penn_parameter_model",
    )


def build_legacy_powertrain_parameter_nn_multihead() -> Model:
    """Rebuild the legacy ``DL_main_11.py`` network for Keras 3 weights.

    TensorFlow/Keras 2.10 cannot directly load the Keras 3 zip container. This
    builder recreates the layer order before reading ``model.weights.h5``.
    """
    F_in = layers.Input(shape=(6,), name="FD_in")
    R_in = layers.Input(shape=(6,), name="RD_in")
    Machine_EFF_in = layers.Input(shape=(7,), name="Machine_EFF_in")
    beta_in = layers.Input(shape=(7,), name="beta_in")
    Cp_F_in = layers.Input(shape=(6,), name="Cp_F_in")
    Cp_R_in = layers.Input(shape=(6,), name="Cp_R_in")

    x1 = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(F_in)
    x1 = layers.Dropout(0.3)(x1)
    x1 = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x1)
    x1 = layers.Dropout(0.3)(x1)
    x1 = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x1)
    raw_F = layers.Dense(1, activation=None, name="raw_F")(x1)

    x2 = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(R_in)
    x2 = layers.Dropout(0.3)(x2)
    x2 = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x2)
    x2 = layers.Dropout(0.3)(x2)
    x2 = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x2)
    raw_R = layers.Dense(1, activation=None, name="raw_R")(x2)

    x3 = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(Machine_EFF_in)
    x3 = layers.Dropout(0.3)(x3)
    x3 = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x3)
    x3 = layers.Dropout(0.3)(x3)
    x3 = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x3)
    raw_Machine_EFF = layers.Dense(1, activation=None, name="raw_Machine_EFF")(x3)

    x4 = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(beta_in)
    x4 = layers.Dropout(0.3)(x4)
    x4 = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x4)
    x4 = layers.Dropout(0.3)(x4)
    x4 = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x4)
    raw_beta = layers.Dense(1, activation=None, name="raw_beta")(x4)

    x5 = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(Cp_F_in)
    x5 = layers.Dropout(0.3)(x5)
    x5 = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x5)
    x5 = layers.Dropout(0.3)(x5)
    x5 = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x5)
    raw_Cp_F = layers.Dense(1, activation=None, name="raw_Cp_F")(x5)

    x6 = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(Cp_R_in)
    x6 = layers.Dropout(0.3)(x6)
    x6 = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x6)
    x6 = layers.Dropout(0.3)(x6)
    x6 = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x6)
    raw_Cp_R = layers.Dense(1, activation=None, name="raw_Cp_R")(x6)

    Aux_in = layers.Input(shape=(8,), name="Aux_in")
    x7 = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(Aux_in)
    x7 = layers.Dropout(0.3)(x7)
    x7 = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x7)
    x7 = layers.Dropout(0.3)(x7)
    x7 = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x7)
    raw_Aux = layers.Dense(1, activation=None, name="raw_Aux")(x7)
    Aux_Pack_extra_kW = AuxTanhScale(50.0, name="Aux_Pack_extra_kW")(raw_Aux)

    # Ranges reconstructed from Add/Multiply nodes in the legacy config.json.
    Eff_Correct_F = 0.1 + 0.93 * tf.math.sigmoid(raw_F)
    Eff_Correct_R = 0.1 + 0.93 * tf.math.sigmoid(raw_R)
    Machine_EFF = 0.5 + 0.536 * tf.math.sigmoid(raw_Machine_EFF)
    beta = 0.1 + 0.89 * tf.math.sigmoid(raw_beta)
    Cp_Correct_F = 0.1 + 0.95 * tf.math.sigmoid(raw_Cp_F)
    Cp_Correct_R = 0.1 + 0.95 * tf.math.sigmoid(raw_Cp_R)

    params = layers.Concatenate(axis=-1)([
        Eff_Correct_F,
        Eff_Correct_R,
        Machine_EFF,
        beta,
        Cp_Correct_F,
        Cp_Correct_R,
        Aux_Pack_extra_kW,
    ])
    return Model(
        inputs=[F_in, R_in, Machine_EFF_in, beta_in, Cp_F_in, Cp_R_in, Aux_in],
        outputs=params,
        name="powertrain_nn_model",
    )


def _load_keras3_zip_with_legacy_builder(model_path: Path) -> Model:
    """Load weights from a Keras 3 zip file into a TF/Keras 2.10 model."""
    model = build_legacy_powertrain_parameter_nn_multihead()
    layer_map = {
        "dense": "dense",
        "dense_1": "dense_3",
        "dense_2": "dense_6",
        "dense_3": "dense_9",
        "dense_4": "dense_12",
        "dense_5": "dense_15",
        "dense_6": "dense_1",
        "dense_7": "dense_4",
        "dense_8": "dense_7",
        "dense_9": "dense_10",
        "dense_10": "dense_13",
        "dense_11": "dense_16",
        "dense_12": "dense_18",
        "dense_13": "dense_2",
        "dense_14": "dense_5",
        "dense_15": "dense_8",
        "dense_16": "dense_11",
        "dense_17": "dense_14",
        "dense_18": "dense_17",
        "dense_19": "dense_19",
        "dense_20": "raw_F",
        "dense_21": "raw_R",
        "dense_22": "raw_Machine_EFF",
        "dense_23": "raw_beta",
        "dense_24": "raw_Cp_F",
        "dense_25": "raw_Cp_R",
        "dense_26": "dense_20",
        "dense_27": "raw_Aux",
    }
    with zipfile.ZipFile(model_path, "r") as zf:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".h5") as tmp:
            tmp.write(zf.read("model.weights.h5"))
            weights_path = Path(tmp.name)
    try:
        with h5py.File(weights_path, "r") as h5:
            for saved_name, target_name in layer_map.items():
                group = h5[f"layers/{saved_name}/vars"]
                weights = [group[str(i)][()] for i in range(len(group.keys()))]
                model.get_layer(target_name).set_weights(weights)
    finally:
        try:
            weights_path.unlink()
        except OSError:
            pass
    return model


def load_penn_model(model_path: Path) -> Model:
    """Load a saved powertrain PENN model."""
    model_path = Path(model_path)
    try:
        return tf.keras.models.load_model(model_path, compile=False, custom_objects=CUSTOM_OBJECTS)
    except Exception as exc:
        # A Keras 3 .keras file is a zip container that TF/Keras 2.10 may treat
        # as HDF5. Fall back to the compatibility builder in that case.
        if model_path.suffix == ".keras" and zipfile.is_zipfile(model_path):
            print(f"[compatibility] rebuilding the legacy network for {model_path.name}")
            return _load_keras3_zip_with_legacy_builder(model_path)
        raise exc
