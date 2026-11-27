r"""4·5단계 하네스용 연결 파일 (필터 수식 없음).

하네스 check_stage45_mekf.py는 run_mekf(gyro, mag, B_I, sigmas, initial, trace)를 찾는다.
srcs.filters는 같은 일을 run_mekf_from_initial(data, q0, b0, P0, *, Q, R, t0_s, trace)로 한다.
이 파일은 배열을 to_run_input과 같은 시각 격자(자이로 k/10 s, 자력계 1..T s)의 data로 묶어
60초 뒤 부분을 run_mekf_from_initial에 넘기기만 한다. 나머지 표준 이름은 srcs 함수를 그대로 다시 내보낸다.

실행 (my_filter 폴더에서):
    .venv\Scripts\python.exe -B checks\check_stage45_mekf.py --module checks\stage45_adapter.py
"""
import sys
from pathlib import Path

import numpy as np

ME = Path(__file__).resolve().parent.parent
if str(ME) not in sys.path:
    sys.path.insert(0, str(ME))

from srcs.configs.stage3 import GYRO_HZ  # noqa: E402
from srcs.datasets.windows import to_run_input  # noqa: E402,F401
from srcs.filters import (  # noqa: E402,F401
    align_vector, initialize_raw60, mekf_propagate, mekf_update, phi_qd, reset_jacobian, run_mekf_from_initial, wahba,
)
from srcs.filters.acquisition import RAW60_SECONDS  # noqa: E402


def run_mekf(gyro, mag, B_I, sigmas, initial, trace=False):
    """하네스 표준 모양 → run_mekf_from_initial. qhat의 처음 60개는 initial['q_prefix']."""
    gyro, mag, B_I = (np.asarray(x, dtype=np.float64) for x in (gyro, mag, B_I))
    k0 = RAW60_SECONDS * GYRO_HZ
    tail = {
        'gyro_t_s': np.arange(k0 + 1, len(gyro) + 1, dtype=np.int64) / GYRO_HZ,
        'gyro_raw_rad_s': gyro[k0:],
        'mag_t_s': np.arange(RAW60_SECONDS + 1, len(mag) + 1, dtype=np.float64),
        'mag_raw_uT': mag[RAW60_SECONDS:],
        'B_I_uT': B_I[RAW60_SECONDS:],
    }
    out = run_mekf_from_initial(
        tail, initial['q60'], initial['bias60'], initial['P60'],
        Q=sigmas['gyro_rad_s'] ** 2 / GYRO_HZ, R=sigmas['mag_uT'] ** 2, t0_s=float(RAW60_SECONDS), trace=trace,
    )
    qhat = np.concatenate((np.asarray(initial['q_prefix'], dtype=np.float64), out['qhat_wxyz']))
    tr = dict(out['trace'])
    tr['final_P'] = out['final_P']
    return qhat, tr
