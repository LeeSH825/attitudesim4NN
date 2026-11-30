"""Basilisk spacecraft translation supplied on the 1 Hz J2000 mission grid."""

import numpy as np
from Basilisk.architecture import messaging, sysModel


class PrescribedStates(sysModel.SysModel):
    """Publish the spacecraft state for tick k before the field model reads it."""

    def __init__(self, r, v):
        super().__init__()
        self.ModelTag = "prescribedTranslation"
        self.position = np.asarray(r, dtype=np.float64)
        self.velocity = np.asarray(v, dtype=np.float64)
        if (self.position.ndim != 2 or self.position.shape[1] != 3 or len(self.position) == 0
                or self.velocity.shape != self.position.shape):
            raise ValueError("r and v must be matching nonempty (T+1, 3) arrays sampled at 1 Hz")
        if not np.isfinite(self.position).all() or not np.isfinite(self.velocity).all():
            raise ValueError("Prescribed J2000 positions and velocities must be finite")
        if np.any(np.all(self.position == 0, axis=1)):
            raise ValueError("Prescribed spacecraft positions must be away from Earth's center")
        self.scStateOutMsg = messaging.SCStatesMsg()
        self._payload = messaging.SCStatesMsgPayload()

    def UpdateState(self, current_ns):
        index = current_ns // 1_000_000_000
        # The supplied point is the body's origin and center of mass, as in orbit propagation.
        self._payload.r_BN_N = self._payload.r_CN_N = self.position[index].tolist()
        self._payload.v_BN_N = self._payload.v_CN_N = self.velocity[index].tolist()
        self.scStateOutMsg.write(self._payload, current_ns, self.moduleID)
