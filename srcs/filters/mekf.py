"""오른쪽 자세 오차를 쓰는 MEKF의 자이로 전파와 자력계 기반 상태 보정."""

import numpy as np

if "." in __package__:
    from ..attitude.quaternion import body, qexp, qmul, qnormalize, skew
else:
    from attitude.quaternion import body, qexp, qmul, qnormalize, skew


def sensor_variances(sigmas):
    """프로파일의 표본 표준편차를 자이로·자력계의 축별 분산으로 바꾼다."""
    if sigmas["gyro_rad_s"] is None or sigmas["mag_uT"] is None:
        raise ValueError("이 실측 묶음의 필터 잡음(Q·R)이 아직 정해지지 않았습니다.")
    gyro = float(sigmas["gyro_rad_s"])
    mag = float(sigmas["mag_uT"])
    if not 0 <= gyro < np.inf or not 0 < mag < np.inf:
        raise ValueError("유한한 gyro_rad_s ≥ 0, mag_uT > 0이 필요합니다.")
    return gyro**2, mag**2


def propagate_attitude(q, b, gyro, dt):
    """자이로의 구간 평균 각속도(rad/s)로 본체→관성 자세를 dt초 전파한다."""
    omega = np.asarray(gyro, dtype=np.float64) - b
    rotation_vector = omega * dt
    delta_q = qexp(rotation_vector)
    q_next = qnormalize(qmul(q, delta_q))
    return q_next, omega


def propagate_covariance(P, omega, dt, Q, Qb=0.0):
    phi, qd = phi_qd(omega, dt, Q, Qb)
    P_next = phi @ P @ phi.T + qd
    return 0.5 * (P_next + P_next.T)


def mekf_propagate(q, b, P, gyro, dt, Q, Qb=0.0):
    q_next, omega = propagate_attitude(q, b, gyro, dt)
    P_next = propagate_covariance(P, omega, dt, Q, Qb)
    b_next = np.array(b, dtype=np.float64, copy=True)
    return q_next, b_next, P_next


def predict_magnetometer(q, m, B_I):
    """관성계 기준장 B_I를 본체 좌표로 옮겨 자력계 실측값 m과 비교한다."""
    predicted_body_uT = body(qnormalize(q), B_I)
    innovation_uT = m - predicted_body_uT
    return predicted_body_uT, innovation_uT


def magnetometer_correction(P, h, y, R):
    """R은 세 축에 공통인 자력계 잡음 분산(µT²)이다."""
    H = np.zeros((3, 6))
    H[:, :3] = skew(h)
    PHt = P @ H.T
    S = H @ PHt + R * np.eye(3)
    S = 0.5 * (S + S.T)

    # S = L Lᵀ이므로, L과 Lᵀ에 대해 차례로 풀면 K S = P Hᵀ를 만족한다.
    L = np.linalg.cholesky(S)
    Z = np.linalg.solve(L, PHt.T)
    K = np.linalg.solve(L.T, Z).T
    dx = K @ y
    return H, S, K, dx[:3], dx[3:]


def inject_correction(q, b, dtheta, db):
    """dtheta는 현재 본체 축의 회전벡터이므로 기존 자세 오른쪽에 곱한다."""
    delta_q = qexp(dtheta)
    q_post = qnormalize(qmul(q, delta_q))
    b_post = np.asarray(b, dtype=np.float64) + db
    return q_post, b_post


def update_covariance(P, H, K, R, dtheta):
    K = np.asarray(K, dtype=np.float64)

    # Joseph 식. 측정을 반영하되 자세 오차는 아직 주입 전 기준으로 표현한다.
    A = np.eye(6) - K @ H
    P_corrected = A @ P @ A.T + R * (K @ K.T)

    # 자세 오차의 기준을 q_post로 옮기면 자세·바이어스 교차 블록도 함께 바뀐다.
    G = np.eye(6)
    G[:3, :3] = reset_jacobian(dtheta)
    P_post = G @ P_corrected @ G.T
    return 0.5 * (P_post + P_post.T)


def mekf_update(q, b, P, m, B_I, R, *, trace=True, singular_initial_covariance=False):
    """자력계 한 표본을 반영한다. trace를 켜면 갱신 전후 상태와 이득도 반환한다."""
    h, y = predict_magnetometer(q, m, B_I)
    H, _, K, dtheta, db = magnetometer_correction(P, h, y, R)
    q_post, b_post = inject_correction(q, b, dtheta, db)
    P_post = update_covariance(P, H, K, R, dtheta)
    if singular_initial_covariance:
        # 명시적으로 분산이 0인 축은 Joseph 갱신 뒤에도 그대로 남을 수 있다.
        if not np.isfinite(P_post).all():
            raise ValueError("갱신한 공분산의 모든 값은 유한해야 합니다.")
    else:
        np.linalg.cholesky(P_post)

    if not trace:
        return q_post, b_post, P_post, None
    record = {
        "qprior": np.array(q, dtype=np.float64, copy=True),
        "qpost": q_post.copy(),
        "innovation_uT": y,
        "gain_rad_per_uT": K[:3],
        "gain_bias_per_uT": K[3:],
        "correction_rad": dtheta,
        "bias_prior_rad_s": np.array(b, dtype=np.float64, copy=True),
        "bias_post_rad_s": b_post.copy(),
        "covariance_prior": np.array(P, dtype=np.float64, copy=True),
        "covariance_post": P_post.copy(),
    }
    return q_post, b_post, P_post, record


def _coefficients(angle):
    x2 = angle * angle
    if angle < 0.05:
        # 작은 각에서는 Taylor 전개를 쓴다.
        a = 1 / 2 + x2 * (-1 / 24 + x2 * (1 / 720 - x2 / 40320))
        b = 1 / 6 + x2 * (-1 / 120 + x2 * (1 / 5040 - x2 / 362880))
        c = 1 / 24 + x2 * (-1 / 720 + x2 * (1 / 40320 - x2 / 3628800))
        d = 1 / 60 + x2 * (-1 / 2520 + x2 * (1 / 181440 - x2 / 19958400))
    else:
        a = (1 - np.cos(angle)) / x2
        b = (1 - np.sinc(angle / np.pi)) / x2
        c = (1 / 2 - a) / x2
        d = (1 / 3 - 2 * b) / x2
    return a, b, c, d


def _right_jacobian(cross, cross_squared, a, b):
    return np.eye(3) - a * cross + b * cross_squared


def reset_jacobian(dtheta):
    dtheta = np.asarray(dtheta, dtype=np.float64)
    cross = skew(dtheta)
    a, b, _, _ = _coefficients(np.linalg.norm(dtheta))
    return _right_jacobian(cross, cross @ cross, a, b)


def phi_qd(omega, dt, Q, Qb=0.0):
    """상수 각속도 구간의 Φ와 Q_d. Q와 Qb는 자이로·바이어스의 연속 잡음 PSD다."""
    dt = np.float64(dt)
    theta = np.asarray(omega, dtype=np.float64) * dt
    angle = np.linalg.norm(theta)
    cross = skew(theta)
    cross_squared = cross @ cross
    a, b, c, d = _coefficients(angle)
    identity = np.eye(3)

    phi = np.eye(6)
    phi[:3, :3] = identity - np.sinc(angle / np.pi) * cross + a * cross_squared
    phi[:3, 3:] = -dt * _right_jacobian(cross, cross_squared, a, b)

    qd = np.zeros((6, 6))
    qd[:3, :3] = Q * dt * identity
    if Qb > 0:
        qd[:3, :3] += Qb * dt**3 * (identity / 3 + d * cross_squared)
        qd[:3, 3:] = -Qb * dt**2 * (identity / 2 - b * cross + c * cross_squared)
        qd[3:, :3] = qd[:3, 3:].T
        qd[3:, 3:] = Qb * dt * identity
    return phi, qd
