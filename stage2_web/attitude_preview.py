"""Read display samples from the saved body-to-J2000 attitude."""

from bisect import bisect_left, bisect_right
from functools import lru_cache
from math import isfinite, prod
import warnings
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation


class _SavedRows:
    """Random access to a row-major NPY member of the stored attitude NPZ."""

    def __init__(self, stream, trailing_shape):
        self.stream = stream
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported NPY header version in {stream.name}")
        if (not shape or shape[1:] != trailing_shape or shape[0] < 1 or fortran_order
                or dtype.kind not in "fiu"):
            raise ValueError(f"Unexpected attitude array layout in {stream.name}")
        self.count = shape[0]
        self.trailing_shape = trailing_shape
        self.dtype = dtype
        self.offset = stream.tell()
        self.row_bytes = dtype.itemsize * prod(trailing_shape)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        self.stream.seek(self.offset + int(index) * self.row_bytes)
        return np.frombuffer(self.stream.read(self.row_bytes), dtype=self.dtype).reshape(self.trailing_shape)


def attitude_rpy_deg(quaternions):
    """Roll, pitch, yaw in degrees for stored body-to-J2000 wxyz rotations."""
    rotations = Rotation.from_quat(quaternions, scalar_first=True)
    with warnings.catch_warnings():
        # At gimbal lock SciPy chooses zero roll for a valid ZYX decomposition.
        warnings.filterwarnings("ignore", message="Gimbal lock detected", category=UserWarning)
        return rotations.as_euler("ZYX", degrees=True)[..., ::-1]


def read_attitude_preview(source, start_s=None, end_s=None):
    """Use the original quaternion signs and attitude knot/control timestamps."""
    if any(value is not None and not isfinite(value) for value in (start_s, end_s)):
        raise ValueError("시간 범위에 유한한 초 값을 입력하세요.")
    if start_s is not None and end_s is not None and start_s > end_s:
        raise ValueError("시작 시각이 종료 시각보다 늦습니다.")
    with (ZipFile(source) as archive, archive.open("t_s.npy") as times_stream,
          archive.open("q_B_to_I_wxyz.npy") as quaternions_stream):
        timestamps = _SavedRows(times_stream, ())
        attitudes = _SavedRows(quaternions_stream, (4,))
        if len(timestamps) != len(attitudes):
            raise ValueError("자세 시각 수와 쿼터니언 수가 일치하지 않습니다.")
        first = 0 if start_s is None else bisect_left(timestamps, start_s)
        stop = len(timestamps) if end_s is None else bisect_right(timestamps, end_s)
        if first >= stop:
            raise ValueError("선택한 시간 범위에 저장된 자세 표본이 없습니다.")
        indices = np.linspace(first, stop - 1, min(stop - first, 241), dtype=np.intp)
        times = np.array([timestamps[index] for index in indices])
        quaternions = np.stack([attitudes[index] for index in indices])
    roll, pitch, yaw = attitude_rpy_deg(quaternions).T
    w, x, y, z = quaternions.T
    return {
        "t_s": times.tolist(),
        "roll_deg": roll.tolist(), "pitch_deg": pitch.tolist(), "yaw_deg": yaw.tolist(),
        "q_w": w.tolist(), "q_x": x.tolist(), "q_y": y.tolist(), "q_z": z.tolist(),
    }


@lru_cache(maxsize=32)
def saved_attitude_preview(directory, start_s=None, end_s=None):
    """Sample a completed run, including older jobs, on the requested time interval."""
    local_data = directory / "data" / "attitude.npz"
    if local_data.is_file():
        return read_attitude_preview(local_data, start_s, end_s)
    with ZipFile(directory / "results.zip") as archive, archive.open("attitude.npz") as source:
        return read_attitude_preview(source, start_s, end_s)
