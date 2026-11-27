# 6단계 센서 보정 NN 추론: 수식과 규약

작성 2026-11-25. 계획(`구현_계획.md`) 6단계(센서 보정 NN 추론: Gyro CNN, Mag affine + MLP, 은닉 특징)용 정리입니다.

- 기준 원본
  - 모듈: `ORIG\code\gyro.py::GyroNet`, `ORIG\code\b_mag.py::MagHNN`(`ScalarHNN`, `DropConnectLinear`), `ORIG\code\joint_core.py::JointSensors`
  - 만들기와 불러오기: `ORIG\runner.py::make_sensor`, `fresh_models`, `PKG\bee1012\model_assets.py::load_model`
  - 묶음 처리: `PKG\bee1012\correction.py::packet`, `corrected_arrays`
  - 조립: `PKG\bee1012\pipeline.py::run_filter`(sensor_nn_mekf 분기), `PKG\bee1012\mekf.py::run_mekf`
- `ORIG\code\native_adapter.py::Native.sensors`는 GRACE-FO용 변형이다. gyro에서 `bias`를 빼고, Mag 출력이 `m − offset + NN`이다(affine 없음). BEE 다섯 방법은 이 경로가 아니라 `JointSensors.forward`를 쓴다. 은닉 특징을 뽑는 방식은 둘이 같다.
- 비교 하네스: `checks\check_stage6_sensor.py` (10절)
- 원칙 2대로, 식을 먼저 손으로 적은 뒤 맞춰 보는 용도로 읽으세요.
- 숫자는 모두 이 PC에서 2026-11-25에 잰 값입니다.

## 1. 정할 것

| 항목 | 상태 | 내용 | 자세히 |
|---|---|---|---|
| 원본 재현 | 정할 것 없음 | 원본 식 그대로. 아래 3–7절 | 3–7 |
| 코드 위치와 함수 이름 | 사용자 | `srcs` 아래 어디든 된다. 하네스 표준 이름과 다르면 `--name`으로 잇는다 | 10 |
| 모듈의 배치 차원 | 권장 | 모듈은 원본처럼 `(B, N, 3)`을 받게 짠다. 9단계 학습이 배치 128로 돈다. `corrected_arrays`는 필터 하나면 된다 | 8 |

## 2. 규약 한눈에

| 항목 | 규약 |
|---|---|
| 계산 | torch float64, CPU. 모듈은 eval 모드 |
| gyro 입력 | raw gyro `(B, Ng, 3)` [rad/s]. 표본 k는 구간 `[0.1k, 0.1(k+1)]`의 평균 각속도(4·5단계와 같음) |
| Mag 입력 | raw Mag `(B, Nm, 3)` [µT]. 표본 j는 시각 `t = j + 1 s` |
| 출력 | `(보정 gyro (B,Ng,3), 은닉 gyro (B,Ng,240), 보정 Mag (B,Nm,3), 은닉 Mag (B,Nm,192))`. 원본 `JointSensors.forward(p)`의 반환 순서이고, `p = dict(g=…, m=…)` |
| 은닉 특징의 위치 | 입력과 같은 위치. `hg[:, k]`는 gyro 표본 k, `hm[:, j]`는 Mag 표본 j의 특징이다 |
| 인과성 | 보정 gyro의 표본 k는 raw 표본 `k − 510 … k`(51.1초)만 쓴다. Mag는 표본마다 따로 계산한다 |
| 보정 배열 | 처음 60초(gyro 600표본, Mag 60표본)는 raw 그대로. 그 뒤는 30초 묶음마다 앞 510표본 history를 붙여 계산한 값 |
| sensor_nn_mekf | raw60 초기화는 raw로, MEKF는 k = 600부터 보정 배열로. Q, R은 프로파일 σ 그대로 |

## 3. Gyro CNN (`GyroNet`)

### 3.1 입력 정규화

```text
u[b, n, a] = (g[b, n, a] − mean_u[a]) / std_u[a]          a = x, y, z
```

- `mean_u`, `std_u`는 TRAIN 전체 raw gyro의 축별 평균과 표준편차다(9단계 `fit`의 `gmean`, `gstd`). 체크포인트에 버퍼로 들어 있다.
- conv에는 채널 축이 가운데인 `(B, 3, Ng)`로 넣는다(`transpose(1, 2)`).

### 3.2 층과 길이

`cnn`은 `nn.Sequential` 하나이고, 번호가 state_dict 키에 그대로 들어간다(5.1절). 파라미터가 없는 층(0, 3, 4, …)도 번호를 차지하므로 빼면 키가 어긋난다.

| 번호 | 층 | 파라미터 모양 | 출력 길이 (입력 Ng) |
|---|---|---|---|
| 0 | ReplicationPad1d((510, 0)) | – | Ng + 510 |
| 1, 2, 3, 4 | Conv1d(3 → 16, k 7, 팽창 1), BN(16), GELU, Dropout(0.1) | W (16, 3, 7) | Ng + 504 |
| 5, 6, 7, 8 | Conv1d(16 → 32, k 7, 팽창 4), BN(32), GELU, Dropout | W (32, 16, 7) | Ng + 480 |
| 9, 10, 11, 12 | Conv1d(32 → 64, k 7, 팽창 16), BN(64), GELU, Dropout | W (64, 32, 7) | Ng + 384 |
| 13, 14, 15, 16 | Conv1d(64 → 128, k 7, 팽창 64), BN(128), GELU, Dropout | W (128, 64, 7) | Ng |
| 17 | Conv1d(128 → 3, k 1) | W (3, 128, 1) | Ng |

- 패딩은 **왼쪽에만** 510개다. 첫 표본을 그대로 복사한다(0으로 채우지 않는다).
- conv에는 패딩이 없다(`padding=0`). 층마다 길이가 `6·팽창`만큼 준다. 합 `6·(1 + 4 + 16 + 64) = 510`이 패딩과 같아서 출력 길이가 입력과 같다.

### 3.3 각 층의 식

팽창 d인 conv (패딩된 입력 x, 출력 위치 n):

```text
y[b, o, n] = bias[o] + Σ_c Σ_{i=0..6} W[o, c, i] · x[b, c, n + i·d]
```

BN (eval 모드):

```text
ŷ[b, o, n] = (y[b, o, n] − running_mean[o]) / √(running_var[o] + 1e-5) · weight[o] + bias[o]
```

- 18개 체크포인트 전부에서 `running_mean = 0`, `running_var = 1`, `num_batches_tracked = 0`이다(5.3절). 그래서 실제로는 `weight·y/√1.00001 + bias`다. 그래도 식은 버퍼를 읽는 꼴로 짠다. 9단계에서 내가 학습하면 값이 달라질 수 있다.
- eps는 torch 기본값 1e-5다. 빼면 보정량이 cap의 7e-5만큼 달라진다(9.2절).

GELU (torch 기본값, `approximate='none'`):

```text
GELU(z) = 0.5 · z · (1 + erf(z / √2))
```

- tanh 근사를 쓰면 보정량이 cap의 3.7e-3만큼 달라진다.

Dropout(0.1): eval 모드에서는 입력을 그대로 낸다.

### 3.4 출력과 cap

```text
y_out = cnn(u)                                  (B, Ng, 3)로 되돌림
δ     = gyro_std ⊙ y_out                        축별 스케일 [1, 2, 5] °/s (rad/s로)
ĝ     = g + c · tanh(δ / c),   c = residual_cap = 3·σ_g
```

- 보정량 `ĝ − g`는 축마다 ±c 안에 갇힌다. c는 프로파일별 3σ_g다(ST 4.449e-4, BNO 1.639e-3, MTi 3.512e-4 rad/s).
- `gyro_std`는 학습하지 않는 버퍼다. 원본이 `torch.tensor([1, 2, 5])·π/180`을 float32로 만든 뒤 float64로 바꿔서, 값이 `0.01745329238474369…`이다(정확한 π/180보다 상대 7.7e-9 작다). 추론에서는 체크포인트 값이 들어오므로 상관없다. 9단계에서 새로 만들 때만 차이가 난다(8절).
- `gyro_Rot`(3×3)은 쓰이지 않는 0 버퍼다. strict로 불러오려면 버퍼로 있어야 한다.

### 3.5 receptive field와 history

- 출력 표본 k는 패딩된 입력의 `k … k + 510`, 즉 원래 표본 `k − 510 … k`만 쓴다. 511표본(51.1초)이다.
- 그래서 앞에 510표본 이상이 있는 표본(k ≥ 510)은 패딩의 영향을 받지 않는다. 묶음으로 나눠 돌려도, 전체 열을 한 번에 돌려도 같은 값이다(6절).
- `gyro.py::qa`의 `history_seconds 2.55`는 예전 200 Hz 기준 값이다. 10 Hz에서는 51초다.

### 3.6 은닉 특징 (240)

```text
hg = concat( GELU₁[..., −Ng:], GELU₂[..., −Ng:], GELU₃[..., −Ng:], GELU₄[..., −Ng:] )   채널 16 + 32 + 64 + 128
```

- `cnn`의 3, 7, 11, 15번 층(GELU) 출력이다. 각 출력의 **마지막 Ng개** 위치를 잘라 `(B, Ng, c)`로 돌린 뒤 채널 축으로 잇는다.
- 마지막 Ng개를 자르면 위치 n이 원래 gyro 표본 n과 맞는다. 블록별로 쓰는 과거 길이는 7, 31, 127, 511표본(0.7, 3.1, 12.7, 51.1초)이다.
- Dropout은 eval에서 그대로 내므로 4, 8, 12, 16번 출력을 잘라도 같은 값이다. BN 출력(2, 6, …)이나 conv 출력(1, 5, …)은 다르다.

## 4. Mag (`MagHNN` + affine)

### 4.1 입력 정규화

```text
x[b, j, :] = (m[b, j, :] − mmean) / mstd
```

- `mmean`, `mstd`는 `JointSensors`의 버퍼다(TRAIN raw Mag의 축별 평균과 표준편차).
- NN에는 **raw Mag를 정규화한 값**이 들어간다. affine을 거친 값이 아니다.

### 4.2 축별 신경망 (`ScalarHNN` × 3)

축 a(x, y, z)마다 따로 있고, 셋 다 3성분 x 전체를 받는다.

```text
h₀ = x
h_{l+1} = ReLU(W_l · h_l + b_l)        l = 0..3,   폭 3 → 64 → 64 → 64 → 64
o = W_o · h₄ + b_o                     (2,):  o[0] = 평균 μ_a,  o[1] = log-variance
```

- 숨은 층은 `DropConnectLinear`다. 학습 모드에서만 가중치에 dropout(p = 0.01)을 걸고, eval에서는 보통 Linear와 같다. 키도 `weight`, `bias`로 같다.
- 추론에서는 o[0]만 쓴다. o[1]은 9단계 Mag NLL용이고, 원본은 `joint_core.sensor`에서 `clamp(−10, 3)`해 쓴다.

### 4.3 보정 Mag

```text
m̂ = m @ affine_Cᵀ + affine_d + [μ_x, μ_y, μ_z]
```

- 행 벡터 꼴이므로 `C m + d`와 같다. C는 대칭이 아니어서 전치를 빼면 상대 1e-4(약 0.01 µT)가 달라진다.
- C, d는 TRAIN 전체에서 `[m, 1] → m_true` 최소제곱으로 구한 값이다(9단계 `fit`). 체크포인트 버퍼로 들어 있다.

### 4.4 은닉 특징 (192)

```text
hm = concat( h₄ˣ, h₄ʸ, h₄ᶻ )           각 64, ReLU 뒤
```

## 5. 모듈 이름, 체크포인트, 불러오기

### 5.1 state_dict 키 (69개, 파라미터 115,305개)

| 키 | 모양 | 종류 |
|---|---|---|
| `gyro.cnn.{1,5,9,13}.weight` | (16,3,7), (32,16,7), (64,32,7), (128,64,7) | 파라미터 |
| `gyro.cnn.{1,5,9,13}.bias` | (16,), (32,), (64,), (128,) | 파라미터 |
| `gyro.cnn.{2,6,10,14}.weight`, `.bias` | (채널,) | 파라미터 (BN) |
| `gyro.cnn.{2,6,10,14}.running_mean`, `.running_var` | (채널,) | 버퍼 |
| `gyro.cnn.{2,6,10,14}.num_batches_tracked` | () int64 | 버퍼 |
| `gyro.cnn.17.weight`, `.bias` | (3,128,1), (3,) | 파라미터 |
| `gyro.gyro_Rot` | (3,3) | 버퍼 (0, 안 씀) |
| `gyro.residual_cap` | () | 버퍼 (c = 3σ_g) |
| `gyro.mean_u`, `gyro.std_u`, `gyro.gyro_std` | (3,) | 버퍼 |
| `mag.axes.{0,1,2}.hidden.{0,1,2,3}.weight`, `.bias` | (64,3) 또는 (64,64), (64,) | 파라미터 |
| `mag.axes.{0,1,2}.output.weight`, `.bias` | (2,64), (2,) | 파라미터 |
| `mmean`, `mstd`, `affine_C`, `affine_d` | (3,), (3,), (3,3), (3,) | 버퍼 |

- 최상위 모듈 하나 아래에 `gyro`, `mag` 두 자식이 있고, Mag 정규화와 affine 버퍼는 최상위에 있다(`JointSensors`).
- `nn.Conv1d`, `nn.BatchNorm1d`, `nn.Linear`를 그대로 써도 되고 직접 짜도 된다. 키와 모양, dtype만 같으면 된다.
- 모든 실수 텐서는 float64, `num_batches_tracked`만 int64다.

### 5.2 체크포인트 파일

- `PKG\models\inference\<600s|3600s>\<프로파일>\<방법>.pt`. 센서가 든 것은 SENSOR_NN_MEKF, FROZEN_SENSOR_SPLIT, PROPOSED 세 방법이다. 2 × 3 × 3 = 18개다. RAW_SPLIT에는 센서가 없다.
- `torch.load(path, map_location='cpu', weights_only=True)`로 읽으면 dict이고, 키는 `schema`, `weights_set`, `profile`, `arm`, `norm`, `source_checkpoint_sha256`, `source_code_sha256`, `gain`, `sensor`다.
  - `sensor`: 5.1절의 state_dict
  - `gain`: Split 이득망(7단계). SENSOR_NN_MEKF는 `None`
  - `norm`: `gyro_cap_rad_s`, `gmean`, `gstd`, `mmean`, `mstd`, `affine_C`, `affine_d`, `fieldscale`, `alpha`, `bias`, `offset`, `samples`, `role`, `ols_condition`
- 원본 순서(`model_assets.load_model`)
  1. `runner.fresh_models(z['norm'], arm)` → `make_sensor(norm)`: `JointSensors()`를 만들고 norm 값을 버퍼에 넣는다. `residual_cap = gyro_cap_rad_s`, 마지막 1×1 conv와 Mag 평균 머리(`output.weight[0]`, `output.bias[0]`)는 0으로 둔다.
  2. `load_state_dict(z['sensor'], strict=True)`로 파라미터와 버퍼를 모두 덮어쓴다.
  3. `eval()`, `requires_grad_(False)`
- 추론에서는 2번이 모든 값을 덮어쓰므로 1번의 값은 결과에 영향이 없다. 1번은 9단계에서 처음부터 학습할 때의 초기값 규칙이다.
- 출력층만 복사하면 정규화, affine, cap, BN 버퍼가 빠져서 다른 모듈이 된다. 반드시 state_dict 전체를 strict로 넣는다.

### 5.3 체크포인트에서 확인한 값 (18개 전부)

- `residual_cap`은 패키지 `noise_sigmas`의 3σ_g와 같다(차이 0).
- `norm`의 gmean, gstd, mmean, mstd, affine_C, affine_d는 같은 체크포인트의 버퍼와 비트 단위로 같다.
- BN `running_mean = 0`, `running_var = 1`, `num_batches_tracked = 0`이다. 원본은 사전학습(`study.pretrain_sensors`)에서도 연계 학습에서도 센서를 `eval()`로 두고 학습했다. 그래서 BN 통계가 한 번도 갱신되지 않았고, Dropout과 DropConnect도 한 번도 켜지지 않았다.
- 같은 프로파일·가중치 묶음에서도 세 방법의 센서는 서로 다르다. sensor_nn_mekf, frozen, proposed 센서 값이 비트 단위로 다르다. 그래서 0단계 기준 출력의 `gyro_used_rad_s`도 방법마다 다르다.

## 6. 묶음 처리와 보정 배열 (`correction.packet`, `corrected_arrays`)

T초 입력(gyro 10T, Mag T)에서:

```text
gyro_used = raw gyro 복사,  mag_used = raw Mag 복사
off = 60, 90, 120, …  (off < T)
    n  = min(30, T − off)
    lo = max(0, 10·off − 510),   hi = 10·(off + n)
    a  = 10·off − lo                                  (active_start = 510)
    ĝ, hg, m̂, hm = sensor(g = raw[lo:hi], m = raw_m[off:off+n])
    gyro_used[10·off : hi]   = ĝ[a:]
    mag_used[off : off + n]  = m̂
```

- off ≥ 60이면 `10·off − 510 ≥ 90`이라 `max(0, ·)`가 작동하지 않는다. 묶음마다 앞 510표본이 항상 있다.
- 3.5절 때문에 묶음 크기를 바꿔도, 전체 열을 한 번에 돌려도 보정 배열은 같다. 원본 모듈로 잰 차이는 10, 17, 29초 묶음과 전체 열에서 최대 6.5e-19 rad/s(cap의 5e-16)다. 비트 단위로 같지는 않다. 행렬 크기가 달라지면 덧셈 순서가 바뀌기 때문이다.
- history를 510보다 짧게 잡으면 묶음마다 앞쪽 표본이 패딩을 보게 된다(500이면 묶음마다 처음 10표본). 길게 잡는 것은 결과가 같다.
- 마지막 묶음은 짧을 수 있다(T = 90이면 30초 하나, T = 200이면 마지막이 20초).
- 7·8단계에서는 같은 묶음의 은닉 특징을 쓴다. 측정 갱신은 그 초의 마지막 gyro 구간 `a + 10j + 9`의 `hg`와 Mag `hm[:, j]`를 받는다(`native_adapter.Native.advance`, `packet`의 events). 6단계 하네스는 `hg`, `hm` 전체 열을 원본과 비교하므로 이 인덱스는 7단계에서 따로 본다.

## 7. sensor_nn_mekf 조립 (`pipeline.run_filter`)

```text
1. initial = raw60(raw gyro[:600], raw Mag[:60], B_I[:60], σ)       ← 보정 전 raw로
2. gyro_used, mag_used = corrected_arrays(sensor, raw gyro, raw Mag, 30)
3. MEKF: k = 600부터 gyro_used로 전파, (k+1) % 10 == 0이면 mag_used[j]로 측정 갱신
         Q = σ_g²·0.1, R = σ_m² (프로파일 값 그대로)
4. qhat = [initial의 q_prefix 60개, 측정 갱신 뒤 자세들]
```

- raw60은 raw_mekf와 같은 것을 쓴다. 그래서 두 방법의 `initial_q60_wxyz`, `initial_P60`이 같다.
- 지금 `srcs\filters`라면 1번을 `initialize_raw60(raw…, sigmas)`로 구하고, gyro·Mag 키만 보정 배열로 바꾼 data를 `run_mekf_window(data, sigmas, initial=그 결과, trace=True)`에 넣으면 된다. `run_mekf_window`가 initial의 q_prefix를 붙이고 60초 뒤부터 추적한다.
- 하네스는 `run_sensor_nn_mekf(data, sigmas, sensor, trace)`가 있으면 그것을 쓰고, 없으면 `initialize_raw60` + `corrected_arrays` + 4·5단계 연결 파일의 `run_mekf`로 조립한다(10절).

## 8. 7–9단계를 위한 구현 조언

- **torch로 짠다.** 7–9단계는 센서 출력과 은닉 특징을 거쳐 기울기를 흘려야 한다. 모듈 안에서 numpy로 바꾸거나 `torch.no_grad()`를 쓰지 않는다. `no_grad`는 `corrected_arrays`처럼 추론만 하는 바깥 함수에 둔다.
- **float64로 만든다.** 모듈을 만든 뒤 `.double()`을 부르거나 텐서를 `dtype=torch.float64`로 만든다. float32 연산이 하나라도 섞이면 1e-7 수준으로 갈린다.
- **배치 차원을 둔다.** `(B, N, 3)`. 원본 학습은 배치 128이다. 묶음 하나 안의 BN은 eval이라 배치끼리 섞이지 않는다.
- **원본 이름을 그대로 쓴다.** `gyro.cnn.<번호>`, `mag.axes.<축>.hidden.<층>`, `mag.axes.<축>.output`, `mmean` 등. 9단계 `joint_core.frozen`과 `sensor_params`가 `gyro.cnn.`, `mag.`로 시작하는 이름만 학습 대상으로 고른다. 버퍼(정규화, affine, cap, gyro_std)는 학습하지 않는다.
- **학습 중에도 eval로 둔다.** 원본은 학습할 때도 센서를 eval로 둔다(5.3절). 9단계에서 `train()`으로 바꾸면 BN이 배치 통계를 쓰고 Dropout이 켜져서 원본과 다른 학습이 된다.
- **log-variance 머리를 같이 낼 수 있게 한다.** 9단계 Mag NLL에는 o[1]이 필요하다. 원본 `joint_core.sensor`는 같은 숨은 층에서 `o[..., 0]`과 `o[..., 1].clamp(−10, 3)`을 함께 낸다. forward를 두 번 돌리지 않도록 숨은 층 결과를 재사용하게 짜 두면 좋다.
- **새로 만들 때의 초기값**(9단계): norm을 버퍼에 넣고, `residual_cap = gyro_cap_rad_s`, 마지막 1×1 conv 0, Mag 평균 머리(`output` 0행) 0. 그래서 학습 전에는 보정 gyro = raw, 보정 Mag = affine뿐이다. `gyro_std`는 원본처럼 float32로 만든 값이 같은 초기값이다(3.4절). 하네스가 이것을 WARN으로 알려 준다.
- `torch.where`는 두 갈래를 모두 계산한다. 6단계에는 없지만 7단계 쿼터니언을 torch로 옮길 때 주의한다(1단계 메모).

## 9. 확인한 사실과 흔한 실수

### 9.1 확인한 사실 (2026-11-25)

- venv Python으로 패키지 모듈을 부르면 0단계 기준 출력(demo의 sensor_nn_mekf, frozen, proposed)의 `gyro_used_rad_s`, `mag_used_uT`가 비트 단위로 다시 나온다. torch 스레드 1개와 4개 모두 같다.
- demo(BNO, 600s 가중치, NOISE_ONLY 입력)에서 보정의 크기
  - gyro 보정량 RMS는 축별 0.29, 0.58, 0.49 mrad/s다. σ_g(0.55 mrad/s)의 0.5–1.1배이고, 최대는 cap의 0.84배다. 잡음만 있는 데이터에서 CNN은 잡음 크기만큼 값을 고친다.
  - Mag는 affine이 0.22, 0.43, 0.03 µT RMS를 옮기고, NN 항은 0.005, 0.007, 0.002 µT다(proposed는 0.007, 0.027, 0.009). σ_m은 0.6 µT다.
- 내 데이터셋(동봉 가중치는 NOISE_ONLY로 학습됨. 수치 비교일 뿐 성능이 아니다)
  - ST, BNO는 60초 뒤 gyro 보정이 모든 표본에서 cap에 붙는다(|보정량| 중앙값 1.00 cap). gyro b0 0.5 °/s 때문에 정규화 입력이 ST 59σ, BNO 16σ 떨어져 있다(A안, 원본 그대로).
  - MTi는 |보정량| 중앙값이 cap의 0.16–0.41배이고 cap에 붙는 표본이 없다.
  - 패키지 sensor_nn_mekf의 60초–끝 자세 오차 RMS: 600초 창 0600·1986·3428에서 ST 68–121°, BNO 73–99°, MTi 6.8–8.1°. 3600초 창 0114에서 ST 158°, BNO 164°, MTi 3.7°
- 노트대로 독립으로 짠 구현(스크래치, conv는 einsum, BN은 식 그대로)
  - 원본 모듈과 무작위 입력(포화 포함)에서 상대 2.5e-14 이하, demo 보정 배열은 cap의 9.6e-16
  - 내 MEKF 경로까지 붙인 종단: 600초 창 9개 최대 2.2e-11(qhat), 3600초 창 3개 최대 7.3e-13
- 속도: 패키지 `run --method sensor_nn_mekf --trace`는 600초 창 하나에 10–13초(torch 불러오기 포함)다. 보정 배열만(패키지 `corrected_arrays`, 스레드 1개)이면 600초 창 0.18초, 3600초 창 1.2초다.

### 9.2 흔한 실수와 그 크기

독립 구현에 하나씩 넣어 하네스로 잰 값이다. 크기는 하네스가 보이는 값(보정 gyro는 보정량/cap, 나머지는 기준 최대 크기에 대한 상대)이다.

| 실수 | 크기 | 잡는 곳 |
|---|---|---|
| 패딩을 0으로 채움 | 1.95 cap (짧은 입력) | 6 부품 |
| 패딩 없음 | 출력 길이가 줄어 예외 | 6 부품 |
| BN eps 빠짐 | 7.2e-5 cap | 6 부품 |
| GELU tanh 근사 | 3.7e-3 cap | 6 부품 |
| gyro 입력 정규화 없음 | 은닉 gyro 1.07 | 6 부품 |
| 은닉 특징을 BN 출력에서 | 1.23 | 6 부품 |
| 은닉 특징을 앞 Ng개로 자름 | 1.07 (짧은 입력) | 6 부품 |
| gyro_std 곱 없음 | 0.94 cap | 6 부품 |
| cap(tanh) 없음 | 43 cap (포화 입력) | 6 부품 |
| Mag 입력 정규화 없음 | 은닉 Mag 20 | 6 부품 |
| Mag 은닉 특징을 ReLU 전에서 | 0.76 | 6 부품 |
| 평균 대신 log-variance 머리 | 보정 Mag 6.8e-2 | 6 부품 |
| affine C 전치 빠짐 | 1.0e-4 | 6 부품 |
| Mag NN 항 빠짐(affine만) | 3.0e-4 | 6 부품 |
| train 모드로 둠 | 불러온 뒤 바로 | 6 불러오기 |
| history 500표본 | 3.4e-3 cap (묶음마다 처음 10표본) | 6 묶음 |
| 59초부터 보정 | 0.75 cap | 6 묶음 |
| 보정 배열을 한 칸 밀어 씀 | 1.55 cap | 6 묶음 |

- 수치로 같아서 못 잡는 것: Dropout 층 출력에서 은닉 특징을 자름(eval에서 GELU와 같음), history를 510보다 길게 잡음, BN·conv를 직접 짬(반올림 차이만).
- 위 실수 가운데 13개(수식 실수)는 하네스가 "이 실수와 같음"으로 이름까지 알려 준다.

## 10. 하네스 사용법

```powershell
cd C:\Users\Xynus_Main\Downloads\Thesis\my_filter
```

```powershell
.venv\Scripts\python.exe -B checks\check_stage6_sensor.py
```

```powershell
.venv\Scripts\python.exe -B checks\check_stage6_sensor.py --dataset data\sensor_3600s --n-windows 1
```

- 기본 대상은 `srcs` 아래 `.py` 전부(하위 폴더 포함)다. srcs 안의 파일은 패키지 모듈로 불러오므로 상대 import만 쓰면 된다. srcs 밖의 파일은 `--module 파일.py`로 더한다. 이름이 다르면 `--name 표준이름=내이름`.
- 없는 함수는 건너뛴다(SKIP). 모듈부터 만들어 돌려 봐도 된다.
- `run_sensor_nn_mekf`도 `run_mekf`도 없으면 `checks\stage45_adapter.py`(4·5단계 연결 파일)를 자동으로 불러와 그 `run_mekf`를 쓴다.

| 표준 이름 | 입력 → 출력 | 필요 |
|---|---|---|
| `build_sensor(norm)` | 체크포인트의 norm dict → `torch.nn.Module`. 5.1절 키. 인자 없는 nn.Module 클래스여도 된다 | ○ |
| `load_sensor(path)` | .pt 경로 → strict로 불러 eval로 둔 모듈 | 권장 (없으면 하네스가 build_sensor + strict) |
| 모듈 호출 | `sensor(dict(g=(B,Ng,3), m=(B,Nm,3)))` 또는 `sensor(g, m)` → `(ĝ, hg, m̂, hm)` 튜플(또는 `g, hg, m, hm` 키 dict) | ○ |
| `sensor_features(sensor, g, m)` | 모듈 호출 꼴이 다를 때 같은 4개를 내는 함수 | 선택 |
| `corrected_arrays(sensor, gyro, mag, chunk_s=30)` | gyro (10T,3), Mag (T,3) numpy → `(gyro_used, mag_used)` | ○ |
| `run_sensor_nn_mekf(data, sigmas, sensor, trace=False)` | data = 패키지 run 입력 5키 dict → dict(`qhat_wxyz`, `gyro_used_rad_s`, `mag_used_uT`, `trace`, `initial`) | 선택 |
| `initialize_raw60`, `run_mekf` | 4·5단계 표준 이름(4·5단계 수식 문서 8절) | 종단 조립용 |
| `to_run_input(window_dir, profile)` | 3단계 것 | 데이터셋 묶음 |

**검사 묶음**
- **기준**: 패키지 모듈로 0단계 demo 세 방법의 보정 배열이 비트 단위로 나오는지. 이 문서 3–4절의 식(하네스 안 함수)이 원본 `JointSensors`와 같은지(1e-13). 체크포인트 사실(cap = 3σ_g, BN 버퍼)
- **6 불러오기**: 18개 체크포인트마다 strict 불러오기, 키 집합, 모양·dtype, 값이 체크포인트와 비트 단위로 같은지, 모든 하위 모듈이 eval인지. 참고(WARN): `build_sensor(norm)`이 원본 `make_sensor` 초기값 규칙을 따르는지(8절)
- **6 부품**: 18개마다 무작위 입력 3가지(보통, 포화 40σ, 510표본보다 짧은 120표본)에서 네 출력. 은닉 특징은 블록(16/32/64/128)과 축(64 × 3)별로 본다. 틀리면 9.2절 수식 실수 중 어느 것과 같은지 알려 준다. 같은 입력 두 번이 같은지(Dropout 꺼짐). 선택: `sensor.gyro(raw)`, `sensor.mag(x)` 서브모듈. WARN(7–9단계 준비): 배치 3 입력, 자동미분 기울기가 원본 모듈과 같은지
- **6 묶음**: `corrected_arrays`를 demo 세 방법의 0단계 기준 출력과, 무작위 200초(마지막 묶음 20초)에서 패키지 `corrected_arrays`와. 처음 60초 raw(비트 단위), 묶음 크기 10/17/전체, 전체 열 한 번(61초 이후), 70초 이후 입력을 바꿔도 앞 70초가 그대로인지, history 510(표본 89는 안 쓰고 90은 씀)
- **6 종단**: raw60(raw) + 보정 배열 + MEKF = demo sensor_nn_mekf(q60·P60, 보정 배열, qhat, trace 10키 + 선택 4키)
- **데이터셋** (`--dataset`, 기본 `data\sensor_600s`): 창 3개 × 3 프로파일을 패키지 `run --method sensor_nn_mekf --trace --weights-set <창 길이>`와 비교(동시 3개). 같은 창에서 frozen·proposed 센서의 보정 배열도 비교. 패키지 결과의 참값 오차와 cap 포화 비율을 참고로 보인다
- **공통·패키지**: 입력을 바꾸지 않는지, 출력 float64, 호출 뒤 자동미분 모드가 그대로인지(WARN), original_core SHA-256 18개, models\inference SHA-256 24개, 새 `__pycache__`

**허용 오차** (기본 1e-10, `--tol`)

| 값 | 오차 |
|---|---|
| 보정 gyro | 보정량(ĝ − raw) 차이의 최대값 / cap |
| 은닉 gyro, 은닉 Mag | 블록·축마다 차이의 최대값 / 그 블록 기준 최대 크기 |
| 보정 Mag | 차이의 최대값 / 기준 최대 크기 |
| MEKF trace, qhat, P | 4·5단계와 같음 |
| 자동미분 기울기 | 파라미터마다 상대 1e-9 (WARN) |

**옵션**: `--dataset 폴더`, `--windows 8,200`, `--n-windows`, `--profiles`, `--jobs`, `--no-dataset`, `--verbose`, `--out 파일`, `--tol`, `--seed`

**판정 줄**: "6단계 통과"(6 불러오기·6 부품·6 묶음에 실패 없음), "sensor_nn_mekf 완성"(6 종단·데이터셋까지 실패 없음)

**하네스 자체 확인** (2026-11-25, 이 PC)
- 원본 모듈을 표준 이름으로 감싼 모듈: 600초 데이터셋 9창까지 모두 통과, 오차 0. 약 90초, `--no-dataset`이면 약 12초(PASS 83)
- 노트대로 독립으로 짠 구현(스크래치, srcs 아님): 600초, 3600초 데이터셋 모두 통과, 판정 "sensor_nn_mekf 완성". WARN은 `gyro_std` 초기값(정확한 π/180으로 만듦)과 선택 trace 키 3개다
- 일부러 넣은 실수 18개(9.2절)를 모두 잡는다. 수식 실수 13개는 이름까지 맞힌다. 배치를 받지 못하는 모듈은 WARN 하나만 나고 "6단계 통과"는 그대로다
- 지금 `srcs`(6단계 코드 없음): PASS 11, SKIP 3, 판정 "아직 아님. 없는 필수 함수: build_sensor, corrected_arrays"
- 패키지 original_core SHA-256 18개, models\inference 24개, 새 `__pycache__` 없음을 시작과 끝에 확인한다. 데이터셋은 읽기만 한다
