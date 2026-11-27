"""Apply incoming TLE state estimates inside a running Basilisk simulation."""

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from Basilisk.architecture import messaging, sys_model_task

if "." in __package__:
    from ..scenario.tle import tle_initial_state
else:
    from scenario.tle import tle_initial_state


_SECOND_NS = 1_000_000_000


@dataclass
class TranslationUpdate:
    time_ns: int
    record_index: int
    position_m: np.ndarray
    velocity_m_s: np.ndarray


def translation_updates(plan, epoch, duration):
    """Evaluate SGP4 only at the initial instant and actual reception instants."""
    if (plan.get("plan_version") != 1 or datetime.fromisoformat(plan["start_utc_iso"]) != epoch
            or plan["duration_s"] != duration or not plan["segments"]):
        raise ValueError("Received-TLE plan does not match the scenario epoch and duration")
    updates = []
    for segment in plan["segments"]:
        received_at = datetime.fromisoformat(segment["received_at_utc"])
        if received_at.utcoffset() is None:
            raise ValueError("TLE reception times must include a UTC offset")
        elapsed_ns = ((received_at - epoch) // timedelta(microseconds=1)) * 1000
        if not updates:
            if elapsed_ns > 0:
                raise ValueError("The initial TLE must already be available at the scenario start")
            elapsed_ns, state_epoch = 0, epoch
        else:
            if not updates[-1].time_ns < elapsed_ns <= duration * _SECOND_NS:
                raise ValueError("TLE reception events must be ordered and inside the run")
            state_epoch = received_at
        position, velocity = tle_initial_state(*segment["lines"], state_epoch)
        updates.append(TranslationUpdate(elapsed_ns, segment["index"], position, velocity))
    return updates


def sampled_record_indices(updates, duration):
    """At integer second t use the last state update whose timestamp is <= t."""
    indices = np.empty(duration + 1, dtype=np.int64)
    stop = len(indices)
    for update in reversed(updates):
        first = (update.time_ns + _SECOND_NS - 1) // _SECOND_NS
        indices[first:stop] = update.record_index
        stop = first
    return indices


class ReceiptEvents:
    """Inject a native translation reference for exactly one model update per receipt."""

    def __init__(self, sim, task, spacecraft, field_output, step_ns, updates):
        self.sim = sim
        self.spacecraft = spacecraft
        self.field_output = field_output
        self.step_ns = step_ns
        self.updates = updates[1:]
        self.next_index = 0
        self.knots = {
            "tle_reset_t_s": np.array([u.time_ns / _SECOND_NS for u in self.updates]),
            "tle_reset_r_I_m": np.stack([u.position_m for u in self.updates]),
            "tle_reset_v_I_m_s": np.stack([u.velocity_m_s for u in self.updates]),
            "tle_reset_B_I_uT": np.empty((len(self.updates), 3)),
        }
        self.reference = messaging.TransRefMsg()

        # An extra, unscheduled physics tick can land between normal integrator ticks.
        # Reuse the same initialized models in their normal order. Keeping the normal
        # task's clock and recorders separate preserves the global 1 Hz output grid.
        self.fractional_tick = sys_model_task.SysModelTask(step_ns, 0)
        for model in task.TaskData.TaskModels:
            self.fractional_tick.AddNewObject(model.ModelPtr, model.CurrentModelPriority)

    def apply_through(self, stop_ns):
        while self.next_index < len(self.updates):
            update = self.updates[self.next_index]
            if update.time_ns > stop_ns:
                break
            self.sim.ConfigureStopTime(update.time_ns - 1)
            self.sim.ExecuteSimulation()

            payload = messaging.TransRefMsgPayload()
            payload.r_RN_N = update.position_m.tolist()
            payload.v_RN_N = update.velocity_m_s.tolist()
            self.reference.write(payload, update.time_ns)
            self.spacecraft.transRefInMsg.subscribeTo(self.reference)
            try:
                # Spacecraft.UpdateState first integrates to the event, then latches
                # the reference into its translation states before publishing them.
                if update.time_ns % self.step_ns:
                    self.fractional_tick.ExecuteTaskList(update.time_ns)
                else:
                    self.sim.ConfigureStopTime(update.time_ns)
                    self.sim.ExecuteSimulation()
            finally:
                self.spacecraft.transRefInMsg.unsubscribe()
            # The field model has consumed the new SC state on this same tick.
            self.knots["tle_reset_B_I_uT"][self.next_index] = np.asarray(self.field_output.read().magField_N) * 1e6
            self.next_index += 1
