"""Earth magnetic models for the orbit environment simulation.

Register a builder in MAGNETIC_FIELD_MODELS or pass it as the model setting.
Its signature is builder(epoch, end, satellite_state, body_states, epoch_msg, **options).
body_states maps SPICE target names, including "earth" and "sun", to state messages.
Return (model, output_message). Basilisk schedules the model, and the recorder
reads the output message's magField_N in J2000 components and tesla.
"""

from datetime import datetime, timezone
from math import isfinite

from Basilisk.simulation import magneticFieldCenteredDipole, magneticFieldWMM
from Basilisk.utilities import simSetPlanetEnvironment
from Basilisk.utilities.supportDataTools.dataFetcher import DataFile, get_path


def _connect_native_field(field, satellite_state, body_states, epoch_msg):
    field.planetPosInMsg.subscribeTo(body_states["earth"])
    field.epochInMsg.subscribeTo(epoch_msg)
    field.addSpacecraftToModel(satellite_state)
    return field, field.envOutMsgs[0]


def _wmm2025(epoch, end, satellite_state, body_states, epoch_msg):
    valid_from = datetime(2025, 1, 1, tzinfo=timezone.utc)
    valid_until = datetime(2030, 1, 1, tzinfo=timezone.utc)
    if epoch < valid_from or end > valid_until:
        raise ValueError("The simulation span must lie in the WMM2025 interval 2025.0 to 2030.0")

    field = magneticFieldWMM.MagneticFieldWMM()
    field.configureWMMFile(str(get_path(DataFile.MagneticFieldData.WMM)))
    return _connect_native_field(field, satellite_state, body_states, epoch_msg)


def _centered_dipole(epoch, end, satellite_state, body_states, epoch_msg, *, coefficients_nt=None):
    """Use a fixed, Earth-centered dipole. Optional coefficients are (g10, g11, h11) in nT."""
    field = magneticFieldCenteredDipole.MagneticFieldCenteredDipole()
    simSetPlanetEnvironment.centeredDipoleMagField(field, "earth")
    if coefficients_nt is not None:
        g10, g11, h11 = (float(value) * 1e-9 for value in coefficients_nt)
        if not all(isfinite(value) for value in (g10, g11, h11)):
            raise ValueError("coefficients_nt must contain finite g10, g11 and h11 values")
        field.g10, field.g11, field.h11 = g10, g11, h11
    return _connect_native_field(field, satellite_state, body_states, epoch_msg)


MAGNETIC_FIELD_MODELS = {
    "wmm2025": _wmm2025,
    "centered_dipole": _centered_dipole,
}


def create_magnetic_field(config, epoch, end, satellite_state, body_states, epoch_msg):
    """Connect a selected magnetic model to the spacecraft and SPICE messages."""
    options = dict(config)
    model = options.pop("model")
    if callable(model):
        builder = model
    else:
        try:
            builder = MAGNETIC_FIELD_MODELS[model]
        except KeyError:
            choices = ", ".join(MAGNETIC_FIELD_MODELS)
            raise ValueError(f"Unknown magnetic field model {model!r}. Choose from {choices}") from None
    return builder(epoch, end, satellite_state, body_states, epoch_msg, **options)
