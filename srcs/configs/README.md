# BEE-1012 궤도·환경·자세·참값과 센서 데이터셋 설정

인자 없이 `scenario_config()`를 호출하면 BEE-1012의 첫 TLE를 사용할 수 있는 2026-10-09 02:03:38 UTC부터 28일을 계산합니다. 새 TLE가 들어오면 그 순간의 SGP4 위치·속도로 궤도 상태를 갱신하고, 다음 수신까지 Basilisk가 선택한 동역학으로 궤도를 적분합니다. 기본 환경 출력은 1초 간격이고 자기장 모델은 WMM2025입니다.

| 설정 파일 | 변경할 항목 |
|---|---|
| [orbit.py](orbit.py) | 시작 UTC, 기간, 초기 궤도 입력, TLE 이력 파일과 레코드 선택 |
| [config/spacecraft.json](../../config/spacecraft.json) | 기본 위성 태그와 위성별 질량, 본체 치수, 관성 텐서, 항력·복사압 유효면적과 계수 |
| [config/ground_stations.json](../../config/ground_stations.json) | 기본 지상국, 지상국별 식별자·이름, WGS84 좌표·타원체고, 위성 본체 기준 안테나 지향축·롤 기준축 |
| [environment.py](environment.py) | 중력, 외력, 자기장, SPICE 조회·기록 대상, 내부 적분 간격 |
| [attitude.py](attitude.py) | 자세 유도 모델, 목표 자세 보간점 간격, 태양·지구·지상국 지향 축, 전환 일정과 명령 |
| [actuator.py](actuator.py) | 휠 배치, 회전 관성, 최대 모터 토크, 최대·초기 회전 속도, 제어 주기와 이득 |
| [truth.py](truth.py) | 자이로 및 자력계 참값의 표본 주파수, 한 번에 생성할 구간 길이 |
| [stage3.py](stage3.py) | 센서 데이터셋 입출력 경로, 창 길이, 시드·잡음 배율, 데이터 분할, 물리 모델과 난수열 번호 |
| [sensor_model.jsonc](sensor_model.jsonc) | 센서별 활성 여부, 축별 오차 계수, 잡음 크기, 열 모델, 히터와 자체 자기장 |

## 구현 파일 찾기

| `srcs/` 아래 폴더 | 역할 | 구현 파일 |
|---|---|---|
| `scenario/` | 실행 설정 구성, 수신 시각별 TLE 갱신, 최근접 TLE 선택·전파, 단일 TLE 초기 상태 계산 | [builder.py](../scenario/builder.py), [received_tle.py](../scenario/received_tle.py), [nearest_tle.py](../scenario/nearest_tle.py), [tle.py](../scenario/tle.py) |
| `environment/` | 궤도·환경 시뮬레이션, 외부 위치·속도 적용, 자기장 모델 연결 | [propagation.py](../environment/propagation.py), [prescribed.py](../environment/prescribed.py), [magnetic_field.py](../environment/magnetic_field.py) |
| `dynamics/` | 중력, 항력, 태양복사압 계산 | [gravity.py](../dynamics/gravity.py), [surface_forces.py](../dynamics/surface_forces.py) |
| `recording/` | 시계열 기록, 배열과 실행 설정 저장 | [samples.py](../recording/samples.py), [run_output.py](../recording/run_output.py) |
| `attitude/` | 태양지향 프레임, 시간에 따른 자세·각속도·각가속도, 쿼터니언 연산 | [pointing.py](../attitude/pointing.py), [guidance.py](../attitude/guidance.py), [quaternion.py](../attitude/quaternion.py) |
| `attitude/` | 태양·지구 목표 전환, Basilisk 휠 동역학, 실제 자세와 휠 기록 조회 | [targets.py](../attitude/targets.py), [wheel_dynamics.py](../attitude/wheel_dynamics.py), [actuated.py](../attitude/actuated.py) |
| `attitude/` | 지상국 시선, 이름별 목표 가중치, 유지·전환 일정의 목표 자세 | [ground_station.py](../attitude/ground_station.py), [schedule.py](../attitude/schedule.py), [timed.py](../attitude/timed.py) |
| `truth/` | 참값 시각과 쿼터니언 부호, 구간 평균 각속도, 순간 자기장·위치 | [signals.py](../truth/signals.py), [gyro.py](../truth/gyro.py), [environment.py](../truth/environment.py) |
| `sensors/` | 프로파일과 단위 변환, 그림자·온도·바이어스, 센서 응답과 표본 생성 | [profiles.py](../sensors/profiles.py), [processes.py](../sensors/processes.py), [response.py](../sensors/response.py), [measurements.py](../sensors/measurements.py), [simulation.py](../sensors/simulation.py) |
| `datasets/` | 저장된 데이터 생성 결과 읽기, 비콘 시각별 분할, 참값과 측정값의 창별 저장 및 필터 입력 변환 | [stage2.py](../datasets/stage2.py), [split.py](../datasets/split.py), [writer.py](../datasets/writer.py), [windows.py](../datasets/windows.py) |

시나리오 구성, 궤도·환경 전파, 태양지향 자세 계산에 필요한 공개 함수는 `srcs.api`에서 가져올 수 있습니다.

## 한 번의 실행만 바꾸기

프로젝트 폴더에서 다음과 같이 실행합니다. 이 예에서는 11월 1일 시작 시각에 맞는 TLE를 골라 600초 동안 적분하고 달의 위치를 추가로 기록합니다.

```python
from srcs.api import propagate_environment, scenario_config

cfg = scenario_config(
    duration_s=600,
    epoch_utc_iso="2026-11-01T00:00:00Z",
    tle={"selection": "latest_before_start"},
    ephemeris={"record_positions": ["moon"]},
    sampling={"integration_step_s": 0.5},
)
env = propagate_environment(cfg, output_dir="runs/bee1012_moon_position")
```

- **수신 시 갱신**인 `tle={"selection": "on_tle_arrival"}`이 기본값입니다. 시작 시점까지 이용할 수 있는 TLE로 초기화합니다. 이후 더 최신인 요소가 도착하면 수신 시각의 SGP4 상태로 갱신하고, 다음 갱신까지 Basilisk의 중력·항력·태양복사압 등 선택한 힘을 적용합니다. 동일 원문의 재수신이나 이미 적용한 요소보다 오래된 기록의 지연 도착은 궤도를 재설정하지 않습니다.
- **시각별 최근접 TLE**는 `tle={"selection": "nearest_each_sample"}`로 선택합니다. 같은 위성에 대해 환경 표본 시각(시작 UTC + 경과 초)과 TLE 기준 시각 사이의 절대 시간 차이가 가장 작은 기록을 선택합니다. 이후 시각의 TLE도 후보이며, 두 기록이 같은 거리이면 더 이른 기준 시각을 선택합니다. 기준 시각까지 같은 중복 기록은 파일에서 먼저 나온 것을 사용합니다. 이력 범위 바깥에서는 해당 끝의 기록을 사용합니다.
- **단일 TLE로 궤도 적분**을 하려면 첫 기록 `first`, 지정 기록 `tle={"index": 3}`(0부터 시작), 또는 시작 시각까지의 최신 기록 `latest_before_start`를 선택합니다. 이 세 방식은 TLE로 초기 위치·속도를 만든 뒤 선택한 Basilisk 중력·외력 모델로 적분합니다. 궤도 요소는 `orbit={...}`, J2000 초기 상태는 `cartesian={"r_I_m": r0, "v_I_m_s": v0}`로 지정할 수 있습니다.
- **천체 위치**는 `ephemeris["targets"]`에 지정하면 SPICE 메시지로 사용할 수 있습니다. `ephemeris["record_positions"]`는 조회와 기록을 함께 요청합니다. 위 예에서는 `env["moon_I_m"]`가 생깁니다. 달 중력까지 적용하려면 `dynamics={"third_bodies": ["moon"]}`을 지정합니다.
- **Basilisk 궤도 적분 간격**은 1초를 정수 번으로 나누고 정수 나노초로 표현할 수 있는 값입니다. 예를 들어 0.25초이면 환경 출력 한 행 사이에 네 번 적분합니다. 시각별 TLE 방식은 SGP4로 궤도를 정하므로 별도의 Basilisk 병진 적분을 수행하지 않습니다. 두 방식 모두 600초 실행 결과는 시작·종료 시각을 포함해 601행입니다.
- **관성텐서** `inertia_kg_m2`는 질량중심 기준의 본체 축 3×3 행렬입니다. 생략하면 균일 직육면체의 치수와 질량으로 계산합니다. BEE-1012 시나리오는 항력과 태양복사압을 끈 상태로 시작합니다.

위성 물성은 [config/spacecraft.json](../../config/spacecraft.json)의 `spacecraft` 목록에 보관합니다. `model_tag`가 위성을 식별하고 `default_model_tag`가 기본 위성을 정합니다. 워크벤치에서 등록한 위성은 Python에서도 같은 태그로 읽을 수 있습니다. 예를 들어 `from srcs.configs.spacecraft import get_spacecraft_profile`로 불러와 `scenario_config(spacecraft=get_spacecraft_profile("BEE1012"))`로 지정합니다.

TLE 이력은 [config/tle_histories.json](../../config/tle_histories.json)에 위성별 ID, NORAD 번호, 파일 경로로 등록합니다. 다음 예시는 UEL-Y-Sys의 물성과 TLE를 함께 지정해 매 시각 가장 가까운 기록을 사용합니다.

```python
from srcs.api import scenario_config
from srcs.configs.spacecraft import get_spacecraft_profile

cfg = scenario_config(
    duration_s=600,
    spacecraft=get_spacecraft_profile("UEL-Y-Sys"),
    tle={"history_id": "UEL-Y-Sys", "selection": "nearest_each_sample"},
)
```

BEE-1012 이력의 JSON에 자료 수집 시각(`fetched_utc`)이 있으면 그 값을, 수집 시각이 없는 기록은 공급자 공개 시각(`published_utc`)을 사용합니다. 공개 시각은 실제 수신 시각의 대용값입니다. 실측 수신 로그가 있으면 `received_at_utc`로 우선 적용할 수 있습니다. 같은 위성의 TLE가 두 건인 파일을 쓰는 예는 다음과 같습니다.

```python
cfg = scenario_config(
    duration_s=3600,
    epoch_utc_iso="2026-10-10T12:00:00Z",
    tle={
        "selection": "on_tle_arrival",
        "path": "data/tle/my_satellite.tle",
        "received_at_utc": ["2026-10-10T11:50:00Z", "2026-10-10T12:40:15.250Z"],
    },
    dynamics={"third_bodies": ["moon", "sun"]},
)
```

수신 시각 목록은 TLE 파일 순서대로 기록당 하나씩 입력합니다. 시나리오 시작 시각까지 수신한 기록이 적어도 하나 필요합니다. **시각별 최근접 TLE**는 수신 로그 없이도 사용할 수 있습니다. 이때는 각 1초 표본의 위치·속도를 해당 TLE로 SGP4에서 직접 계산하고 TEME→J2000 회전만 최대 300초 간격으로 계산해 보간합니다.

실행 중 갱신이 일어나면 `environment.npz`의 `tle_reset_t_s`는 각 갱신의 경과 초를, `tle_reset_r_I_m`, `tle_reset_v_I_m_s`, `tle_reset_B_I_uT`는 그 순간의 갱신 직후 위치·속도·자기장을 담습니다. 이 배열은 수신 한 건당 한 행이므로 두 수신이 같은 1초 구간에 들어와도 각각 확인할 수 있습니다.

### 외부 궤도 상태에서 환경 계산

`environment_from_states(cfg, r, v)`는 외부에서 준비한 지구중심 J2000 위치 `r` [m]와 속도 `v` [m/s]를 받습니다. 두 배열의 모양은 `(T+1, 3)`이며, 첫 행은 `epoch_utc_iso`, 이후 행은 1초 간격입니다. `cfg`에 시작 UTC만 주면 행 수에서 기간을 구합니다. `duration_s`를 지정하면 배열의 구간 길이와 일치해야 합니다.

```python
from srcs.api import environment_from_states, make_attitude

env = environment_from_states({"epoch_utc_iso": "2026-10-08T10:56:32Z"}, r, v)
att = make_attitude(env)
```

선택한 자기장 모델과 SPICE 천체 위치·지구 회전을 각 행의 시각에 계산합니다. 결과는 `propagate_environment`와 같은 환경 배열이므로 자세 유도와 참값 생성에 그대로 사용할 수 있습니다.

### 유효면적을 사용하는 힘

아래 숫자는 사용 형식을 보여 주는 예시입니다. 다른 위성이나 실제 실험에는 해당 위성의 면적·계수와 사용할 대기 조건을 입력합니다.

```python
cfg = scenario_config(
    duration_s=600,
    tle={"selection": "first"},
    spacecraft={
        "drag_surface": {"area_m2": 0.04, "cd": 2.2},
        "srp_surface": {"area_m2": 0.04, "cr": 1.3},
    },
    dynamics={
        "atmospheric_drag": {
            "reference_altitude_m": 570_000,
            "reference_density_kg_m3": 1e-13,
            "scale_height_m": 60_000,
        },
        "solar_radiation_pressure": True,
    },
)
```

항력은 지구와 함께 회전하는 지수 대기와 일정 투영면적을 사용합니다. 태양복사압에는 지구 그림자에 따른 태양 가시율을 적용합니다. 자세에 따라 면적이 달라지는 모델은 해당 시각의 자세를 공급하는 사용자 정의 힘으로 연결할 수 있습니다.

### 자세 유도

BEE-1012는 지구 그림자 안에서도 본체 +X축을 위성에서 본 태양 방향으로 향하게 합니다. +Y축은 궤도면 법선을 태양 방향에 수직인 평면에 투영한 방향입니다. `make_attitude`는 기본 1초 간격의 프레임을 연결하며, 환경 출력 사이의 시각에서도 자세와 그 도함수를 반환합니다.

```python
from srcs.api import make_attitude, propagate_environment, scenario_config

cfg = scenario_config(duration_s=600)
env = propagate_environment(cfg)
att = make_attitude(env, cfg)
q_wxyz = att(12.5).as_quat(scalar_first=True)  # 본체 → J2000, [w, x, y, z]
omega_B = att(12.5, 1)                        # 본체 축 각속도 [rad/s]
alpha_B = att(12.5, 2)                        # 본체 축 각가속도 [rad/s²]
```

한 위성에 계속 적용할 지향 모델과 시간 간격은 [attitude.py](attitude.py)의 `ATTITUDE_CONFIG`에서, 태양지향에 쓸 두 본체 축은 같은 파일의 `SUN_POINTING_CONFIG`에서 바꿉니다. 두 축은 서로 수직이어야 합니다. 한 번의 실행에서만 +Z축을 패널 법선, +Y축을 롤 기준으로 쓰려면 다음처럼 지정합니다.

```python
cfg = scenario_config(
    duration_s=600,
    attitude={"sun_axis_B": (0, 0, 1), "roll_axis_B": (0, 1, 0), "knot_step_s": 0.5},
)
```

지향 방식 자체를 바꿀 때는 `attitude={"model": my_guidance}`로 함수를 지정합니다. 함수는 `my_guidance(t_s, r_I_m, v_I_m_s, sun_I_m, **options)` 형식으로 모든 보간점의 시각, 지구중심 J2000 위성 위치·속도와 태양 위치를 받습니다. 모델에 추가한 설정은 키워드 인자로 전달됩니다. 반환값은 시각별 본체 → J2000 회전행렬 `(N, 3, 3)` 또는 회전 `N`개를 담은 SciPy `Rotation`입니다.

### 반작용휠로 태양지향에서 지구지향으로 전환하기

반작용휠의 시각별 명령(`commands`)을 쓸 때는 `attitude.initial_target`으로 초기 지향 대상을 지정합니다. 태양(`sun`, 기본값), 지구 중심(`earth`), 또는 등록한 지상국 ID를 선택할 수 있습니다. 위성은 선택한 대상의 자세와 추적 각속도로 시작해 첫 명령까지 그 대상을 추적합니다. 0초에 다른 목표를 명령하면 초기 자세에서 새 목표로 기동합니다.

아래 예에서는 10초에 지구 중심을 향하도록 명령하고, 110초에 다시 태양을 향하도록 명령합니다. 기본 지구지향 자세에서는 +Z축이 위성에서 지구 중심을 향하고 +Y축이 궤도면 법선을 향합니다. 명령이 제어 갱신 사이에 들어오면 다음 제어 시각에 적용됩니다. 위성의 회전과 정착 시간은 본체 관성, 휠 제원과 제어 이득에 따라 결정됩니다.

```python
from math import degrees
from srcs.api import make_attitude, propagate_environment, scenario_config

cfg = scenario_config(
    duration_s=180,
    attitude={
        "model": "reaction_wheels",
        "initial_target": "sun",
        "commands": [{"time_s": 10, "target": "earth"}, {"time_s": 110, "target": "sun"}],
    },
    actuator={"wheel_product_id": "CubeSpace-CW0057"},
)
att = make_attitude(propagate_environment(cfg), cfg)
actual = att(20.0)
target, _, _ = att.reference(20.0)
error_deg = degrees((target.inv() * actual).magnitude())
time_s = att.telemetry["t_s"]
wheel_torque = att.telemetry["wheel_torque_Nm"]     # 시각 × 휠, 적용한 모터 토크
wheel_speed = att.telemetry["wheel_speed_rad_s"]   # 시각 × 휠, 본체에 대한 휠 회전 속도
```

- **제품 선택**은 [reaction_wheels.json](../../config/reaction_wheels.json)의 ID를 사용합니다. 위 예시의 CW0057은 플라이휠 관성 9.510×10⁻⁶ kg·m², 공칭 전압에서 최대 10,000 rpm, 정격 각운동량에서 토크 2 mN·m입니다. 시뮬레이션에서는 이 토크를 일정한 모터 토크 한계로 쓰고 최대 속도를 rad/s로 환산합니다. 플라이휠 관성은 제조사 ICD 표 17의 값을 SI 단위로 변환했습니다. [CubeSpace 제품 사양](https://www.cubespace.co.za/uploads/34b307ae-c14a-4702-b913-e2bc06b9467e.pdf#page=2) · [CubeWheel NanoSat ICD](https://www.cubespace.co.za/uploads/6ada434d-efa5-4ec4-a7dc-57f11a3f2efc.pdf#page=17)
- **기본 제품**을 바꾸려면 같은 JSON의 `default_product_id`를 예를 들어 `"CubeSpace-CW0057"`로 지정합니다. 초기값 `null`은 [actuator.py](actuator.py)의 합성 예제값을 사용합니다. 실행별로 `wheel_product_id`를 지정하면 다른 제품을 선택할 수 있습니다.
- **휠 배치와 조정**은 `actuator.wheel`에 공통 설정을, `actuator.wheels`에 본체 기준 회전축 `axis_B`와 개별 휠의 설정을 지정합니다. 같은 항목은 개별 휠 값이 우선합니다. 네 개의 기울어진 휠을 쓰면 세 방향을 제어할 수 있도록 네 회전축을 모두 입력합니다.
- **본체·제어기**는 [위성 물성](../../config/spacecraft.json)에 지정한 휠 고정 상태의 위성 전체 관성텐서와 [actuator.py](actuator.py)의 `gains`를 씁니다. `K`는 자세 오차, `P`는 각속도 오차에 대한 이득입니다. `control_step_s`는 제어·동역학·상태 기록 주기이며, `attitude.knot_step_s`는 움직이는 태양·지구 **목표**를 보간하는 간격입니다.
- **Basilisk 폐루프**에서는 `attTrackingError`가 목표와 현재 상태를 비교하고, `mrpFeedback`이 본체 토크를 계산합니다. `rwMotorTorque`가 토크를 개별 휠에 배분하면 `reactionWheelStateEffector`와 `Spacecraft`가 휠과 본체의 운동을 함께 적분합니다. 최대 모터 토크는 휠별로 제한됩니다. 속도 한계에 도달하면 추가 가속 방향의 명령을 차단하므로 이산 제어 한 스텝 동안 속도가 한계를 소폭 넘을 수 있습니다. [Basilisk 공식 폐루프 예제](https://avslab.github.io/basilisk/examples/scenarioAttitudeFeedbackRW.html) · [휠 모델](https://avslab.github.io/basilisk/Documentation/simulation/dynamics/reactionWheels/reactionWheelStateEffector.html)
- **모델 범위**는 궤도·환경 계산에서 얻은 궤도와 태양 위치를 입력으로 받는 별도 회전 동역학입니다. 균형 휠, 이상적인 상태 피드백, 본체 외란 토크 0을 가정합니다. `att(t, 1)`은 실제 본체 각속도이며 기록 시각에서는 적분값을 그대로 재현합니다. 기록 사이의 자세와 도함수는 자세·각속도를 함께 사용하는 Hermite 보간으로 구합니다. `att(t, 2)`는 그 보간의 각가속도입니다.

### 지상국 지향과 시간 지정 전환

기본 지상국 `yonsei_science_hall`은 연세대학교 신촌캠퍼스 과학관(322동) 옥상의 AERONET 관측점 **북위 37.56443°, 동경 126.93479°**를 기준으로 합니다. **7층 옥상 안테나**의 WGS 84 타원체고는 과학관 옥상 관측점의 해발고도 97 m에 EGM96 지오이드고 약 22.8 m를 더한 **약 120 m**를 대표값으로 사용합니다. 안테나 실측 좌표가 있으면 [지상국 목록](../../config/ground_stations.json)의 해당 기록을 수정합니다. [과학관 옥상 관측 위치](https://www.mdpi.com/2076-3417/11/22/10755) · [AERONET 관측점 좌표·고도](https://www.mdpi.com/2072-4292/15/14/3621)

목록의 `default_station_id`는 기본 지상국을 지정합니다. `ground_stations`에는 지상국별 값을, `station_defaults`에는 높이나 축을 생략한 지상국에 적용할 값을 보관합니다. `axis_B`, `roll_axis_B`는 해당 지상국을 지향할 때 쓰는 위성 본체 축이며 기본 안테나 지향축은 +Z입니다.

자동 통과 지향은 아래처럼 `attitude` 설정에 추가합니다. `min_elevation_deg`는 해당 지상국의 수평면을 기준으로 하는 고도각(0~90°)입니다. 조건을 만족하는 동안 지상국이 우선하고, 통과가 끝나면 원래 시간표의 현재 목표로 복귀합니다. `slew_s`는 시간 지정 기동의 진입·복귀 각각에 적용됩니다. 반작용휠의 시각별 명령 모드에서는 휠 제어기가 기동 시간을 결정합니다. `min_contact_s`(최소 가시 시간)보다 짧은 구간은 건너뛰고 기존 목표를 유지합니다. 생략하면 시간 지정 기동은 `slew_s`의 두 배, 휠 명령 모드는 0초입니다. 실행 전체가 한 구간 안에 있으면 길이와 관계없이 지상국을 추적합니다.

```python
cfg.setdefault("attitude", {})["station_visibility"] = {
    "station_id": "yonsei_science_hall",
    "min_elevation_deg": 20.0,
    "slew_s": 10.0,
    "min_contact_s": 20.0,
}
```

`make_attitude(env, cfg)`로 생성한 자세의 `station_access_intervals_s`에서 지상국을 추적한 시작·종료 시각 쌍(경과 초)을, `station_skipped_intervals_s`에서 최소 가시 시간보다 짧아 건너뛴 구간을 조회할 수 있습니다. 옵션을 생략하거나 `None`으로 설정하면 기존 지향 일정을 그대로 사용합니다.

워크벤치에서 저장한 지상국은 Python에서도 같은 식별자로 불러올 수 있습니다. 아래는 BEE-1012 합성 궤도에서 과학관이 보이는 120초를 택한 지향 예입니다.

```python
from srcs.api import make_attitude, phase_ids, propagate_environment, scenario_config, schedule_weight
from srcs.configs.ground_stations import get_ground_station_profile, ground_station_settings

station = get_ground_station_profile("yonsei_science_hall")
station_id = station["station_id"]

schedule = {
    "initial_target": "sun",
    "transitions": [
        {"start_s": 10, "end_s": 40, "target": station_id},
        {"start_s": 80, "end_s": 110, "target": "sun"},
    ],
}
cfg = scenario_config(
    duration_s=120,
    epoch_utc_iso="2026-10-10T03:39:00Z",
    attitude={
        "model": "reaction_wheels",
        "ground_stations": {station_id: ground_station_settings(station)},
        "schedule_s": schedule,
    },
)
att = make_attitude(propagate_environment(cfg), cfg)
weight = schedule_weight([10, 25, 40], schedule, target=station_id)   # [0, 0.5, 1]
phase = phase_ids([0, 10, 40, 80, 110], schedule)                    # [0, 1, 2, 3, 4]
```

`scheduled_pointing`은 일정에 따른 목표 자세를 반환합니다. `earth_pointing`은 전환 없이 지구 중심만 추적하며, `earth_axis_B`가 지구 중심을, `earth_roll_axis_B`가 궤도면 법선 쪽을 향합니다. 일정·명령·반복은 받지 않고 `station_visibility`만 함께 쓸 수 있습니다. `reaction_wheels`는 같은 목표를 추적하는 실제 자세를 반환하며, `att.reference(t)`에서 목표도 조회할 수 있습니다. 지상국 이름은 즉시 명령 `commands`에도 그대로 사용합니다. 한 실행에서는 `commands`와 `schedule_s` 중 하나로 목표를 지정합니다.

가중치는 각 전환의 5차 곡선을 따릅니다. 구간 번호는 시간 순서로 부여하며 짝수는 유지, 홀수는 전환입니다. 경계 시각은 새 구간에 속합니다. `[a, b, c, d]`는 태양→지구→태양의 두 전환을 뜻하는 단축 형식이며, 이때 `schedule_weight(t, schedule)`는 지구 가중치입니다. 이름별 일정에서는 `target=`을 생략하면 첫 번째 전환의 도착 목표에 대한 가중치를 얻습니다. 빈 일정은 구간 번호와 기본 가중치를 모두 0으로 반환합니다.

### 자세·각속도·자기장 참값

```python
from srcs.api import make_attitude, propagate_environment, scenario_config, truth_signals

cfg = scenario_config(duration_s=600, truth={"gyro_rate_hz": 10, "mag_rate_hz": 1})
env = propagate_environment(cfg)
att = make_attitude(env, cfg)
truth = truth_signals(att, env, 0, 600, cfg=cfg)
```

예제의 10/1 Hz 설정에서 600초 구간의 자세는 0초와 600초를 포함해 6001개입니다. 본체 각속도는 각 0.1초 구간의 평균 6000개를, 자기장은 1초부터 600초까지의 순간값 600개를 얻습니다. 반작용휠 모드에서는 자세 유도에서 적분한 본체 자세와 각속도를 사용합니다.

| 반환 키 | 시각·좌표계·단위 |
|---|---|
| `t_gyro_edges_s`, `q_true_wxyz` | 자이로 구간 양 끝 시각 [s]과 본체 → J2000 단위 쿼터니언 [w, x, y, z] |
| `omega_true_BI_B` | 각 구간에서 본체 축 각속도의 3점 Gauss–Legendre 평균 [rad/s]. 구간 안에 휠 제어 시각이 있으면 그 경계에서 적분을 나눠 시간 가중 평균을 계산 |
| `t_mag_s`, `mag_true_B_uT` | 자력계 시각 [s]과 그 순간의 본체 축 자기장 [µT] |
| `B_I_uT`, `r_I_m` | 같은 시각의 J2000 자기장 [µT]과 지구중심 J2000 위성 위치 [m] |
| `mag_edge_indices_global` | 각 자력계 시각에 해당하는 자이로 경계 번호, 시나리오 0초 기준 `int64` |

긴 실행에서는 `iter_truth_chunks(att, env, cfg=cfg)`를 순회해 기본 하루 분량씩 처리할 수 있습니다. 인접 구간은 끝·시작 자세 하나를 공유합니다. 이어 붙일 때는 두 번째 구간부터 `t_gyro_edges_s`와 `q_true_wxyz`의 첫 행을 한 번씩 제외합니다. `truth_signals`로 구간을 따로 계산할 때는 앞 구간의 `q_true_wxyz[-1]`을 `previous_q`로 넘겨 부호를 잇습니다.

실행별로 표본 주파수와 분할 길이를 바꾸려면 `scenario_config(truth={"gyro_rate_hz": 20, "mag_rate_hz": 2, "chunk_duration_s": 600})`로 설정한 뒤 참값 함수에 `cfg=cfg`를 전달합니다. 주파수는 양의 정수 Hz이고 자이로 주파수는 자력계 주파수의 정수배입니다. 환경 격자 사이의 자력계 시각에서는 자기장을 3차 스플라인으로, 위치를 위치·속도 Hermite 스플라인으로 보간합니다. TLE가 갱신되면 수신 시각에서 구간을 나눕니다. 수신 직전의 위치와 자기장은 이전 TLE 구간의 값만으로 계산하며, 수신 순간부터는 새 TLE 위치·속도와 그 위치에서 구한 자기장을 사용합니다.

마지막 1초 표본과 다음 수신 사이에 자력계 표본이 있으면, 이전 구간의 마지막 두 표본에서 구한 가속도와 자기장 변화율로 남은 시간을 외삽합니다. 이전 구간에 한 점만 있는 경우에는 그 점의 속도와 자기장을 유지합니다.

### 자이로·자력계 측정값

`iter_truth_chunks`가 궤도·자세를 센서가 보는 본체 축 참값으로 바꾸고, `iter_sensor_chunks`가 여기에 센서 오차를 적용합니다. 같은 `env`가 두 함수에 들어가는 이유가 있습니다. 참값 생성에서는 궤도상의 관성계 자기장 `B_I_uT`를 자세로 회전시켜 본체 축 자기장을 구합니다. 측정값 생성에서는 위성 위치 `r_I_m`와 태양 위치 `sun_I_m`로 일조 여부를 구해 센서 온도와 위성 자체 자기장을 계산합니다. [참값 생성](../truth/signals.py) · [측정값 생성](../sensors/simulation.py)

```python
from srcs.api import (
    scenario_config, propagate_environment, make_attitude,
    iter_truth_chunks, iter_sensor_chunks,
)

cfg = scenario_config(duration_s=600, truth={"gyro_rate_hz": 10, "mag_rate_hz": 1})
env = propagate_environment(cfg)                 # 궤도와 환경을 1초 간격으로 계산
att = make_attitude(env, cfg)                    # 시각별 본체 자세와 각속도
truth_chunks = iter_truth_chunks(att, env, cfg=cfg)  # 구간 평균 각속도와 본체 축 자기장

for raw in iter_sensor_chunks(truth_chunks, env, "MTI2_COMMON_SPEC"):
    gyro_t, gyro = raw["gyro_t_s"], raw["gyro_raw_rad_s"]  # 시간 [s], 본체 xyz [rad/s]
    mag_t, mag = raw["mag_t_s"], raw["mag_raw_uT"]        # 시간 [s], 본체 xyz [µT]
```

이미 0초부터의 참값 딕셔너리 하나를 가지고 있다면 `truth_chunks` 자리에 `[truth]`를 넘깁니다. 예제의 600초 동안 자이로는 10 Hz로 6,000개, 자력계는 1 Hz로 600개의 3축 측정값을 생성합니다. `window_s`는 백색 잡음의 시드를 바꾸는 간격입니다. 기본값은 600초이고, 3600초 또는 연속 난수열(`None`)도 쓸 수 있습니다. 온도와 느린 바이어스는 전체 구간에서 이어집니다.

#### 설정 계수가 측정식에 들어가는 위치

센서별 값을 바꿀 때는 `srcs/configs/sensor_model.jsonc`의 `profiles`에서 장치 이름을 찾습니다. `enabled`는 생성 여부, `rng_id`는 해당 장치의 고유 난수열 번호입니다. `gyro`와 `mag`에 각 장치의 계수를 입력하고, 모든 장치가 공유하는 기준 온도와 열 모델은 최상위 `reference_C`와 `temperature`에 입력합니다. 출력 폴더의 `profiles.json`에는 해당 실행에 사용한 값이 저장됩니다. [센서 계수 원본](sensor_model.jsonc)

각 시각에서 공통 응답은 아래 식입니다. `x`는 본체 축 3성분 열벡터, `⊙`는 같은 축끼리의 곱입니다. 코드에서는 표본을 행으로 쌓으므로 `C x`를 `x @ C.T`로 계산합니다. [설정값의 단위 변환](../sensors/profiles.py) · [센서 응답식](../sensors/response.py)

```text
ΔT = T − reference_C  (해당 센서의 use_temperature가 true일 때)
ΔT = 0                (false일 때)
A(x,T) = (1 + s + ks·ΔT) ⊙ (C x) + b0 + kb·ΔT
자이로 raw = A(구간 평균 각속도, T_g) + 느린 바이어스_g + σ_g·z_g
B_s = 본체 축 지구 자기장 + 일조 시 태양전지 자기장 + 히터 작동 시 히터 자기장
자력계 raw = A(B_s, T_m) + a2 ⊙ B_s² + a3 ⊙ B_s³ + 느린 바이어스_m + σ_m·z_m
```

| JSONC 계수 | 식에 적용하는 방법 |
|---|---|
| `gyro.use_temperature`, `mag.use_temperature` | 프로파일마다 독립적으로 설정합니다. `false`이면 해당 센서의 `kb·ΔT`와 `ks·ΔT`가 0이 됩니다. 입력한 계수는 저장되므로 다시 켜면 같은 값을 씁니다. 잡음, 느린 바이어스, 일조·히터 자체 자기장은 원래 설정대로 계산합니다. |
| `b0_deg_s`, `b0_uT` / `kb_deg_s_per_C`, `kb_uT_per_C` | `b0`는 기준 온도의 영점 오차, `kb·ΔT`는 그 온도에서 벗어났을 때 더해지는 오차입니다. 자이로 계수는 °/s에서 rad/s로 환산합니다. |
| `scale_percent`, `ks_percent_per_C` | 각각 100으로 나눈 `s`, `ks`가 축별 감도 `1 + s + ks·ΔT`를 정합니다. |
| `cross_percent` 또는 `cross_deg` | 각각 100으로 나눈 값 또는 각도의 탄젠트로 `C[0,1], C[0,2], C[1,2]`를 채웁니다. 예를 들어 `C[0,1]`은 입력 y 성분이 출력 x에 섞이는 비율입니다. |
| `sunlit_C`, `eclipse_C`, `temperature.tau_s` | 일조·그림자에 따른 목표 온도와 그 목표에 접근하는 시상수입니다. 자이로는 한 표본 구간의 중점 온도 `T_g`, 자력계는 관측 순간 온도 `T_m`를 씁니다. |
| `slow_bias_sd_deg_s`, `slow_bias_sd_uT`, `slow_bias_tau_s` | 각 축의 느린 바이어스가 갖는 표준편차와 상관시간입니다. 이전 값에 곱하는 비율은 `exp(−Δt / slow_bias_tau_s)`입니다. |
| `platform_sunlit_uT`, `platform_heater_uT`, `heater_period_s`, `heater_duty`, `heater_phase_s` | 앞의 두 벡터가 해당 조건에서 `B_s`에 더해집니다. 히터는 `(t − phase) mod period < duty × period`인 동안 켜집니다. |
| `nonlinear_a2_uT_at_50uT`, `nonlinear_a3_uT_at_50uT` | 기준 자기장 `NONLINEAR_REFERENCE_UT`의 제곱·세제곱으로 나누어 `a2`, `a3`를 구합니다. 기본 50 µT 기준에서 x축 설정이 둘 다 5 µT이고 `B_s,x = +25 µT`이면 x축 비선형 오차는 `5 × (25/50)² + 5 × (25/50)³ = 1.875 µT`입니다. |
| `noise_asd_deg_s_sqrt_hz`, `noise_rms_uT` | 자이로는 잡음밀도를 rad/s/√Hz로 환산해 `√(gyro_rate_hz / 2)`(10 Hz에서 `√5`)를 곱하고, 자력계는 RMS 값을 그대로 씁니다. 여기에 `NOISE_SCALE`을 곱한 `σ_g`, `σ_m`로 표준정규 난수 `z`의 크기를 정합니다. |

### 센서 데이터셋 생성

반복해서 쓸 값은 `srcs/configs/stage3.py`에서 설정하고 Python을 새로 실행합니다. 데이터 생성 결과 ZIP을 푼 폴더 또는 `stage2_web/runtime/jobs/<작업 ID>`를 입력으로 사용합니다. 출력은 새 폴더나 빈 폴더를 지정합니다. [센서 데이터셋 생성 설정](stage3.py)

| 설정 | 적용 위치와 초기값 |
|---|---|
| `STAGE2_SOURCE_DIR`, `DATASET_OUTPUT_DIR` | 입력과 출력 경로입니다. 초기값은 둘 다 `None`이며, 이 경우 CLI에서 두 경로를 지정합니다. |
| `WEB_DATASET_ENABLED` | 웹의 **결과 ZIP에 센서 데이터셋 포함** 체크박스의 초기값입니다. 기본값은 `False`입니다. 로컬에는 센서 카드에서 선택한 센서의 측정값을 생성합니다. [웹 사용법](../../stage2_web/README.md) |
| `SENSOR_MODEL_PATH`, `RECEIPTS_PATH` | 이 폴더의 `sensor_model.jsonc`와 `data/beacon/bee1012_bcn_receipts_20261125.csv`를 읽습니다. CSV의 `received_utc`가 TEST 창을 정합니다. |
| `SENSOR_TYPES` | 센서 종류별 이름, 기본 프로파일과 온도 지원 여부 등을 정의합니다. 웹 생성 화면은 이 목록으로 프로파일·온도 선택 양식을 만듭니다. 새 종류를 추가할 때는 해당 센서의 참값·측정 모델과 출력도 구현해야 합니다. |
| `WEB_DEFAULT_SENSOR_TYPES` | 웹 생성 화면을 처음 열 때 배치할 센서 종류입니다. 기본값은 `("gyro", "mag")`이고, 실행마다 **센서 추가·제거**에서 바꿀 수 있습니다. |
| `WINDOW_S`, `SEED`, `NOISE_SCALE` | 한 창은 기본 600초입니다. 기본 시드는 11이고 백색 잡음 표준편차 배율은 1.0입니다. |
| `GUARD_WINDOWS`, `TRAIN_FRACTION`, `GUARD_TRAIN_VAL_BOUNDARY` | TEST 창 양쪽에서 기본 1개씩 제외합니다. 남은 창 중 시간순으로 앞 80%를 TRAIN, 나머지를 VAL로 둡니다. 경계 보호가 켜져 있고 두 집합이 모두 있으면 마지막 TRAIN 창 하나를 GUARD로 옮깁니다. |
| `TAIL_POLICY` | 모델 선택은 VALID 전체 창을 사용합니다. v1에서 지원하는 꼬리 정책은 `"discard"`로, 마지막 불완전 창을 제외합니다. |
| `gyro_rate_hz`, `mag_rate_hz` | 두 센서의 주파수를 실행마다 직접 지정합니다. 양의 정수 Hz이며, 자이로 주파수는 자력계 주파수의 정수배입니다. 궤도 환경은 1 Hz입니다. |
| `EARTH_RADIUS_M`, `NONLINEAR_REFERENCE_UT`, `REFERENCE_C` | 원통 그림자의 지구 반경, 비선형 계수의 기준 자기장(기본 50 µT), 독립 V5 함수의 기준 온도입니다. 확장 센서 모델의 기준 온도는 JSONC의 `reference_C`입니다. |
| `V5_TEMPERATURE_CONFIGS` | 독립 V5 검산용 상수·사인파 온도 설정입니다. `affine_output`의 `temperature_config`에 `V5_TEMPERATURE_CONFIGS["constant"]` 또는 `["sinusoid"]`를 넘깁니다. 직접 작성하는 경우 기준 온도 `reference_C`와 사인파의 `phase_rad`까지 명시합니다. |
| `GYRO_WHITE_ID`, `MAG_WHITE_ID`, `GYRO_BIAS_ID`, `MAG_BIAS_ID` | 각 난수열에 부여한 고유 번호입니다. 백색 잡음은 창마다, 느린 바이어스는 임무 전체에서 각 센서의 난수열을 사용합니다. |

예를 들어 `stage3.py`에서 두 경로를 아래처럼 지정한 뒤 프로젝트 폴더에서 실행할 수 있습니다.

```python
STAGE2_SOURCE_DIR = Path("runs/stage2")
DATASET_OUTPUT_DIR = Path("data/sensor_600s")
```

```powershell
.venv\Scripts\python.exe -B -m srcs.datasets
```

한 번의 실행만 바꿀 때는 아래처럼 인자를 줍니다. 입력과 출력 경로, `--window-s`, `--seed`, `--noise-scale`, `--timestamps`, `--profiles`는 각각 대응하는 설정값을 덮어씁니다.

```powershell
.venv\Scripts\python.exe -B -m srcs.datasets runs/stage2 data/sensor_600s --window-s 600
.venv\Scripts\python.exe -B -m srcs.datasets runs/stage2 data/sensor_3600s --window-s 3600
```

파일 입력에서는 `environment/run.json`의 `config.epoch_utc_iso`가 이 임무의 시작 시각입니다. 이 값으로 비콘 수신 UTC를 임무 경과 초로 바꿔 TEST 창을 정하고, `manifest.json`과 실행 기록에서 기간을 대조합니다. 마지막에 제외된 구간의 길이는 `split_lock.json`의 `tail_policy.discarded_s`에 기록됩니다.

메모리에서 직접 `write_dataset`을 호출할 때는 해당 참값을 생성한 시나리오 설정의 `epoch_utc_iso`를 필수 인자 `epoch_utc`로 넘깁니다.

```python
from srcs.api import iter_truth_chunks, write_dataset

manifest = write_dataset(
    "data/sensor_600s",
    iter_truth_chunks(att, env, cfg=cfg),
    cfg["duration_s"],
    env=env, epoch_utc=cfg["epoch_utc_iso"], window_s=600,
)
```

| 출력 | 내용 |
|---|---|
| `split_lock.json` | 전체 창의 전역 시작·끝 시각, 분할, 검증용 선택 창, 비콘 원본 SHA-256 |
| `windows/NNNN/` | 저장 대상 창의 `truth.npz`, `field_reference.npz`, 활성 센서별 NPZ와 각 파일의 SHA-256을 담은 `receipt.json` |
| `profiles.json`, `protocol.json` | 센서 계수와 온도 설정, 시드·난수열 규칙·잡음 배율·창 길이·분할 개수 |
| `manifest.json` | 완료 상태 `READY`, 창 경로와 해시, 프로파일별 잡음 표준편차. `generator_files_sha256`은 `srcs/sensors/*.py` 각 파일의 해시이고, `generator_sha256`은 경로와 해시를 정렬한 목록 전체의 해시입니다. |

GUARD 구간도 센서 온도와 느린 바이어스 계산을 진행해 다음 저장 창의 시작 상태를 잇습니다. 창 파일에는 임무 시작 기준 시각을 저장합니다. 기존 데이터셋을 `to_run_input(window_dir, profile)`로 읽으면 저장된 시각과 표본 수에서 당시의 자이로 주파수를 확인하고 각 센서의 시각을 창 시작 기준으로 바꿉니다. 이후 설정에서 자이로 주파수를 바꿔도 이전 데이터셋의 시간 간격을 복원할 수 있습니다. [저장](../datasets/writer.py) · [창 분할](../datasets/split.py) · [데이터 생성 결과 파일 읽기](../datasets/stage2.py)

센서별 선택으로 생성한 데이터는 `manifest.json`의 `sensor_profiles`에서 각 종류에 저장된 프로파일을 확인할 수 있습니다. 예를 들어 Gyro와 Mag의 장치가 다르면 `to_run_input(window_dir, gyro_name, mag_profile=mag_name)`으로 두 파일을 같은 창에서 읽습니다.

아래 회귀 검사는 백색 잡음만 적용한 NPZ의 바이트, 생성기 해시와 필수 시작 UTC를 확인합니다.

```powershell
.venv\Scripts\python.exe -B -m unittest discover -s checks -p 'test_stage3_*.py'
```

원본 비교 하네스에 `--also-noise-store`를 주면 확장 모델 검사를 마친 뒤 잡음 전용 경로로 만든 600초·3600초 창도 원본 prepare 결과와 대조합니다.

## 결과 확인과 재실행

`output_dir`에 새 폴더나 빈 폴더를 지정하면 환경 배열은 `environment.npz`, 적용된 설정은 `run.json`에 저장됩니다. JSON에는 사용한 TLE 원문·기록 번호·기준 시각, 초기 J2000 위치·속도, 배열 단위, 라이브러리 버전과 NPZ의 SHA-256이 포함됩니다. 수신 시 갱신·시각별 최근접 방식에서는 `env["tle_record_index"][k]`가 `env["t_s"][k]`에 적용한 원본 이력 번호입니다. `config.tle.segments`에 각 기록이 적용된 1초 표본 범위가 있고, 수신 시 갱신 방식은 사용 가능 시각(`received_at_utc`), 시각의 출처(`availability_source`), 상태를 갱신한 경과 초(`reset_s`)까지 포함합니다. 상태 갱신은 위치·속도에 단차를 만들 수 있습니다. 메모리에서 배열만 쓸 때는 `output_dir`를 생략합니다.

내장 모델로 저장한 실행은 같은 소프트웨어 환경에서 기록된 설정으로 다시 호출할 수 있습니다.

```python
import json
from pathlib import Path

record = json.loads(Path("runs/bee1012_moon_position/run.json").read_text(encoding="utf-8"))
env = propagate_environment(record["config"])
```

사용자 정의 Python 모델은 함수 식별자를 기록합니다. 재실행할 때는 해당 함수와 그 함수가 사용한 외부 데이터를 다시 연결해야 합니다.
