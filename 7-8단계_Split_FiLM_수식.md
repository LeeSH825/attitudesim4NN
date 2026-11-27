# 7·8단계 Split-KalmanNet과 은닉 특징 + FiLM: 수식과 규약

작성 2026-11-26. 계획(`구현_계획.md`) 7단계(Split-KalmanNet, 특징 없음)와 8단계(은닉 특징 + FiLM)용 정리입니다.

- 기준 원본
  - 이득망, 특징, 상태: `ORIG\code\model.py::Adapter` (`__init__`, `initial_state`, `features`, `factors`, `bounded_feature`)
  - 측정 갱신과 전파 순서: `ORIG\code\native_adapter.py::Native.update`, `Native.advance`
  - trace 경로와 특징 정규화: `ORIG\code\af_core.py::Gain` (`update`, `advance`, `context_fit`)
  - 창 하나 실행: `PKG\bee1012\split_filter.py::run_split`, 묶음: `PKG\bee1012\correction.py::packet`
  - 만들기와 불러오기: `ORIG\runner.py::fresh_models`, `raw_features`, `PKG\bee1012\model_assets.py::load_model`
  - 특징 정규화 값을 구하는 곳(9단계): `ORIG\study.py::refit_context`, `initial`
- `Adapter.forward()`는 예전 0.005초 전파 경로라 쓰지 않는다. BEE 경로는 `Native.advance`의 dt = 0.1이다(3절).
- 비교 하네스: `checks\check_stage78_split.py` (11절)
- 원칙 2대로, 식을 먼저 손으로 적은 뒤 맞춰 보는 용도로 읽으세요.
- 숫자는 모두 이 PC에서 2026-11-26에 잰 값입니다.

## 1. 정할 것

| 항목 | 상태 | 내용 | 자세히 |
|---|---|---|---|
| 원본 재현 | 정할 것 없음 | 원본 식 그대로. 아래 3–8절 | 3–8 |
| 코드 위치와 함수 이름 | 사용자 | `srcs` 아래 어디든 된다. 하네스 표준 이름과 다르면 `--name`으로 잇는다 | 11 |
| 특징 플래그 `context` | 권장 | 이득망 안의 독립 플래그로 둔다. 원본은 `context = (arm == 'PROPOSED')`로 특징과 연계 학습을 묶었다 | 9.1 |
| 배치 차원 | 권장 | 상태와 입력을 `(B, ·)`로 받게 짠다. 9단계 학습이 배치 128로 돈다. `run_split`은 필터 하나면 된다 | 9.2 |
| 묶음 단위 함수 | 권장 | `split_advance`(10초 묶음 하나). 9단계 truncated BPTT가 이 단위로 돈다 | 9.2 |

## 2. 규약 한눈에

현재 Python 구현의 `run_split`과 `run_split_window`는 기본값 `initial="direct"`로 0초부터 추적한다. `q0`를 생략하면 본체 축과 관성 축이 일치하는 자세 `[1, 0, 0, 0]`을 쓴다(w, x, y, z 순서). 원하는 시작 자세는 `q0=...`로 전달하며, 필터는 이를 단위 쿼터니언으로 정규화한다. 원본 실험처럼 처음 60초의 센서 관측으로 자세를 구하려면 `initial="raw60"`을 지정한다.

실행 후 `result["initial"]`에서 자세의 출처(`default`, `user`, `raw60`), 추적 시작 시각(`tracking_start_s`), 실제 적용한 자세(`q_wxyz`)를 확인할 수 있다. `result["initial_state"]`에는 첫 자이로 전파 전의 자세 이력, GRU 은닉 상태와 갱신 횟수도 들어 있다.

| 항목 | 규약 |
|---|---|
| 계산 | torch float64, CPU. 모듈은 eval 모드 |
| 공칭 상태 | 자세 `q`(wxyz, body → inertial)만. gyro 바이어스 상태가 없다. 오차는 자세 3차원 |
| 전파 | `q ← normalize(q ⊗ Exp(g_k · 0.1))`. `g_k`는 쓰는 gyro(raw_split은 raw, frozen·proposed는 6단계 보정값) |
| 측정 갱신 시점 | gyro k를 전파한 직후 `(k + 1) % 10 == 0`이면 Mag `j = (k + 1)/10 − 1`로 갱신. 첫 갱신은 direct에서 k = 9, j = 0, t = 1 s이며 raw60에서 k = 609, j = 60, t = 61 s다 |
| 측정 갱신 입력 | `m_j`(쓰는 Mag, µT), `B_I,j`(µT), 은닉 gyro `hg[k]`(그 초의 마지막 gyro 구간 `k = 10j + 9`), 은닉 Mag `hm[j]` |
| 상태 튜플 | `(q, h1, h2, ppq, pq, oq, pm, count)` 8개. 측정 갱신마다 다음 갱신으로, 묶음마다 다음 묶음으로 넘긴다(6절) |
| 자세 갱신 | `q⁺ = normalize(q⁻ ⊗ Exp(dx))`, `dx = K·혁신·D`. dx를 이 문서에서 **자세 갱신량**이라 부른다(trace 키 이름은 `correction_rad`) |
| 상수 | `D = π/90`(축마다, 2°), `s = mag_scale = norm['fieldscale']`(TRAIN `|B_I|` 중앙값, BNO 600s 35.64 µT) |
| 시작 자세 | direct는 0초의 `q0`, raw60은 원시 gyro·Mag와 관성계 기준 자기장으로 구한 60초의 `q60` |
| 출력 | `qhat[j]` = t = j + 1 s의 자세. direct는 1초부터 매초 Split의 `q⁺`를 기록한다. raw60은 처음 60개에 `q_prefix`를 기록하고 61초부터 Split의 `q⁺`를 기록한다 |

## 3. 전파 (`Native.advance`)

```text
q ← normalize( q ⊗ Exp(g_k · Δt) ),   Δt = 0.1 s
Exp(θ) = [ cos(|θ|/2),  sin(|θ|/2)/|θ| · θ ]
```

- `q`: 지금 자세. `g_k`: gyro 표본 k(구간 `[0.1k, 0.1(k+1)]`의 평균 각속도, rad/s). `Δt`: 표본 간격.
- MEKF 전파에서 바이어스를 빼는 항과 공분산 전파만 없는 꼴이다. 1단계 `qexp`와 같은 식이고, 원본은 `0.5·sinc(|θ|/(2π))·θ`로 쓴다(torch `sinc(x) = sin(πx)/(πx)`).
- 정규화는 전파마다 한다. 단위 쿼터니언끼리의 곱이라 빼도 10⁻¹⁵ 수준만 달라진다(10.2절).
- `Adapter.forward()`의 `qexp(gyro·0.005)`를 10번 하는 경로는 예전 200 Hz용이다. 10 Hz 데이터에 쓰면 한 초에 실제 회전의 1/20만 돈다(10.2절).

## 4. 특징 (`Adapter.features`)

측정 갱신 한 번의 입력은 전파 뒤 자세 `q`(= q⁻)와 상태의 `ppq, pq, oq, pm, count`, 그리고 `m`, `B_I`다.

### 4.1 자세 차분

```text
xp = Log(q⁻¹ ⊗ pq) / D
xa = Log(q⁻¹ ⊗ ppq) / D
xo = Log(q⁻¹ ⊗ oq) / D
Δ₁ = xp − xa,   Δ₂ = xp − xo          (첫 갱신이면 둘 다 0)
```

- `pq`: 직전 측정 갱신의 사후 자세 q⁺. `ppq`: 직전 측정 갱신의 사전 자세 q⁻. `oq`: 그보다 한 번 앞 측정 갱신의 사후 자세.
- `Log`: 회전 벡터(rad). 1단계 `qlog`와 같은 식(음의 스칼라부는 부호를 뒤집고, 벡터부 크기 1e-8 미만이면 `2 + |v|²/3`).
- 나누는 `D`(2°)는 단위를 맞추는 상수다. 결과는 "2° 몇 개" 단위다.
- `Δ₁`을 항별로 읽으면, `xp`는 직전 q⁺가 지금 q⁻에서 본 회전이고 `xa`는 직전 q⁻가 본 회전이다. 차이는 직전 측정 갱신이 자세를 얼마나 옮겼는지(직전 자세 갱신량)에 가깝다.
- `Δ₂`는 직전 두 사후 자세 사이의 회전, 곧 1초 동안의 사후 자세 변화에 가깝다.
- 첫 갱신(`count == 0`)에서는 `ppq = pq = oq = 시작 자세`라 차분이 뜻이 없어 0으로 둔다. `torch.where(count == 0, 0, ·)`이고, `count`는 `(B, 1)`이라 축 3개에 그대로 퍼진다.

### 4.2 예측 자기장, Jacobian, 혁신

```text
hp = R(q)ᵀ (B_I / s)                    = body(q, B_I / s)
J  = [hp]× · D                           (열마다 D를 곱함)
ν  = m / s − hp                          혁신 (정규화 단위)
Δm = (m − pm) / s                        (첫 갱신이면 0)
```

- `s`: mag_scale. 자기장을 대략 크기 1로 만드는 상수다.
- `hp`: 지금 사전 자세로 예측한 본체 자기장(정규화 단위). 1단계 `body()`와 같은 외적 식이다.
- `[hp]×`: 외적 행렬(`skew`). `[a]× b = a × b`.
- `J`: MEKF의 측정 Jacobian `[h]×`를 정규화 단위와 D 단위로 바꾼 것이다. 원본은 `skew(hp) * D`로, D가 마지막 축(열)에 곱해진다. 세 성분이 같아서 실제로는 스칼라 곱과 같다.
- `ν`: 측정 자기장과 예측 자기장의 차이. 4·5단계 MEKF의 `innovation`을 s로 나눈 값이다.
- `Δm`: 직전 측정 갱신의 Mag와의 차이.

### 4.3 두 가지 입력 (각 18차원)

```text
f1 = [ Δ₁ (3), Δ₂ (3), hp (3), vec(J) (9) ]
f2 = [ ν  (3), Δm (3), hp (3), vec(J) (9) ]
```

| 성분 번호 | f1 | f2 |
|---|---|---|
| 0–2 | Δ₁ = xp − xa | ν (혁신) |
| 3–5 | Δ₂ = xp − xo | Δm |
| 6–8 | hp | hp |
| 9–17 | vec(J), 행 우선 (`J.flatten(1)`: J₀₀, J₀₁, J₀₂, J₁₀, …) | 같음 |

- f1은 가지 1(G1)의 입력으로 자세 쪽 정보이고, f2는 가지 2(G2)의 입력으로 관측 쪽 정보다.
- `features`는 `(f1, f2, J, ν)` 네 개를 낸다. J와 ν는 5절 이득과 6절 자세 갱신에 다시 쓴다.

## 5. 이득 (`Adapter.factors`)

### 5.1 가지 하나의 구조

가지 1은 `l1 → GRU1 → l2`, 가지 2는 `l3 → GRU2 → l4`다. 두 가지의 구조는 같다.

```text
a   = W₀ f + b₀                       Linear(18, 480)       l1.0 / l3.0
r   = ReLU(a)                         (8단계: a에 FiLM을 먼저 적용, 8.4절)
y, h ← GRU(r, h)                       GRU(480, 36, 2층)      GRU1 / GRU2
G   = W₂ ReLU(W₁ y + b₁) + b₂          Linear(36, 36), ReLU, Linear(36, 9)   l2 / l4
G   ← reshape(G, 3×3), 행 우선
```

- `h`: GRU hidden `(2, B, 36)`. 층마다 하나씩이다. 상태 튜플의 `h1`(가지 1), `h2`(가지 2)다.
- `y`: 둘째 층의 출력 `(B, 36)`. 길이 1인 시퀀스라 새 hidden의 둘째 층과 같다.
- nn.GRU에는 `(시퀀스 1, B, 480)`로 넣는다(`unsqueeze(0)`). 출력 `z[0]`이 y다.

### 5.2 GRU 한 층 (PyTorch 식)

```text
[i_r, i_z, i_n] = W_ih x + b_ih          (108 = 3 × 36, 순서 r, z, n)
[h_r, h_z, h_n] = W_hh h + b_hh
r = σ(i_r + h_r)                         리셋 게이트
z = σ(i_z + h_z)                         갱신 게이트
n = tanh(i_n + r ⊙ h_n)                  후보
h' = (1 − z) ⊙ n + z ⊙ h
```

- `x`: 첫 층은 480차원 입력 r, 둘째 층은 첫 층의 새 hidden(36). `h`: 그 층의 이전 hidden.
- `σ`: 시그모이드. `⊙`: 성분곱.
- `n`의 `r ⊙ h_n`에서 r은 `b_hh`가 더해진 뒤의 `h_n`에 곱한다. `W_hh h`에만 곱하면 다른 식이다.
- 층 사이 dropout은 0이다. 그래서 GRU는 train과 eval이 같다.
- 키: `GRU1.weight_ih_l0 (108, 480)`, `weight_hh_l0 (108, 36)`, `bias_ih_l0`, `bias_hh_l0`, 같은 꼴로 `_l1`(입력 36).

### 5.3 이득과 단위

```text
K = G1 · Jᵀ · G2                         (3×3, 정규화 단위)
K_rad/µT = diag(D) · K / s               (trace `gain_rad_per_uT`)
```

- `G1`: 가지 1(f1)의 3×3 출력. `G2`: 가지 2(f2)의 3×3 출력. 원본은 `g1 @ J.transpose(1, 2) @ g2`다.
- 꼴은 칼만 이득 `K = P Hᵀ S⁻¹`과 같다(G1 ↔ P, Jᵀ ↔ Hᵀ, G2 ↔ S⁻¹). 그러나 G1, G2가 실제 P, S⁻¹이라는 것은 확인되지 않았다(패키지 CODE_READING_ORDER 6절).
- 초기값(9단계에서 새로 만들 때): `l2.2`(G1 마지막 층) weight 0, bias = `vec(I)`. `l4.2`(G2) weight 0, bias = `alpha·vec(I)`. 그래서 학습 전 이득은 `K = alpha·Jᵀ`다. `alpha = 0.5 / ((rad(2)²·max|B|² + σ_m²) / s²)`(9a `fit`)이고, BNO 600s는 185.0다.
- 학습된 체크포인트에서도 `l2.2.bias`는 I에 가깝고(최대 0.97) `l4.2.bias`는 alpha·I에 가깝다(184.98).

## 6. 측정 갱신과 상태 전달 (`Native.update`)

```text
f1, f2, J, ν = features(q⁻, m, B_I, ppq, pq, oq, pm, count)
G1, G2, K, h1, h2 = factors(f1, f2, J, h1, h2, hg, hm)
dx = (K ν) ⊙ D                           자세 갱신량 [rad]
q⁺ = normalize( q⁻ ⊗ Exp(dx) )           오른쪽 주입
새 상태 = (q⁺, h1, h2, ppq = q⁻, pq = q⁺, oq = 이전 pq, pm = m, count + 1)
```

- `K ν`: 정규화 단위의 갱신 방향. `⊙ D`로 rad로 바꾼다.
- 오른쪽 주입은 MEKF와 같은 규약이다(`q = q̂ ⊗ Exp(δθ)`).
- 새 상태의 각 성분이 다음 측정 갱신에서 맡는 역할:

| 성분 | 새 값 | 다음 갱신에서 |
|---|---|---|
| `q` | q⁺ | 10번 전파한 뒤 다음 q⁻가 된다 |
| `h1`, `h2` | GRU 새 hidden | 다음 GRU 입력 hidden |
| `ppq` | 이번 q⁻ | xa의 기준 |
| `pq` | 이번 q⁺ | xp의 기준 |
| `oq` | **이전** `pq`(직전 갱신의 q⁺) | xo의 기준 |
| `pm` | 이번 m | Δm |
| `count` | count + 1 | 0이 아니면 차분을 쓴다 |

- 원본 반환 순서는 `post, h1, h2, q, post, pq, m, count + 1`이다(`q`는 사전 자세, 마지막 `pq`는 갱신 전 상태의 pq).

### 6.1 초기 상태 (`Adapter.initial_state`)

```text
q_start = q0 (direct) 또는 q60 (raw60)
(q_start, h1⁰, h2⁰, q_start, q_start, q_start, 0 (B,3), 0 (B,1))
```

- `h1⁰`, `h2⁰`: 버퍼 `hidden1_initial`, `hidden2_initial` `(2, 1, 36)`을 `(2, B, 36)`으로 늘려 복사한 것. 0이 아니다(값 크기 최대 2.9).
- `count`는 원본에서 float64 `(B, 1)` 0이다. 하네스도 이 꼴로 넣는다.
- 새 창(새 시퀀스)일 때만 초기 상태를 만든다. 묶음 경계(30초)에서는 상태 8개를 **그대로** 다음 묶음으로 넘긴다. h만 넘기거나 q만 넘기면 다른 필터가 된다(10.2절).

### 6.2 trace 키 (측정 갱신마다)

| 키 | 값 | 모양 |
|---|---|---|
| `qprior`, `qpost` | q⁻, q⁺ | (n, 4) |
| `innovation_normalized` | ν | (n, 3) |
| `innovation_uT` | ν·s | (n, 3) |
| `gain_normalized` | K | (n, 3, 3) |
| `gain_rad_per_uT` | `D[:, None]·K / s` (행마다 D) | (n, 3, 3) |
| `correction_rad` | dx (자세 갱신량) | (n, 3) |
| `projected_gyro`, `projected_mag` | z_g, z_m (8.3절). 특징 없는 두 방법은 0 | (n, 8) |
| `time`, `gyro_available_time` | 갱신 시각 61, 62, … s | (n,) |
| `preceding_segment_dt` | 0.1 | (n,) |
| `native_gyro_index`, `mag_index` | **묶음 안** 인덱스(510 + 10j + 9, j) | (n,) |

- 패키지 trace는 원본 `Gain.update`의 trace 경로가 만든다. 이 경로와 trace 없는 빠른 경로(`Native.update`)의 qhat은 비트 단위로 같다(10.1절).
- `native_gyro_index`와 `mag_index`는 묶음 시작 기준이라 묶음 크기에 따라 바뀐다. 하네스는 비교하지 않는다.

## 7. 창 하나 실행 (`split_filter.run_split`)

아래 의사코드는 원본 실험의 `initial="raw60"` 경로다. 기본 direct 경로는 0초의 `q0`로 상태를 만들고 `off = 0`부터 같은 전파·갱신을 수행한다.

```text
1. initial = raw60(raw gyro[:600], raw Mag[:60], B_I[:60], σ)         ← 보정 전 raw로 (MEKF와 같음)
2. state = 없음
   off = 60, 90, 120, …  (off < T),  n = min(30, T − off)
       lo = max(0, 10·off − 510),  a = 10·off − lo
       ĝ, hg, m̂, hm = sensor(g = raw[lo : 10(off+n)], m = raw_m[off : off+n])     (raw_split: ĝ = raw, m̂ = raw_m, hg = 0, hm = 0)
       state가 없으면 state = initial_state(q60)
       j = 0 … n−1:
           k = 0 … 9:  q ← normalize(q ⊗ Exp(ĝ[a + 10j + k]·0.1))
           state ← 측정 갱신(state, m̂[j], B_I[off + j], hg[a + 10j + 9], hm[j])
           qhat[off + j] = q⁺
       gyro_used[10·off : 10(off+n)] = ĝ[a:],  mag_used[off : off+n] = m̂
3. qhat[:60] = initial의 q_prefix
```

- 센서 묶음은 6단계 `corrected_arrays`와 같다(앞 510표본 history). 7·8단계에서는 같은 묶음의 은닉 특징 `hg[a:]`, `hm`도 함께 쓴다.
- raw_split의 특징은 `runner.raw_features`로 0이다(`hg (B, N, 240)`, `hm (B, N, 192)`). 이득망이 context = False라 쓰이지 않는다.
- 측정 갱신의 `hg`는 그 초의 **마지막** gyro 구간(10j + 9) 것이다. 첫 구간(10j)으로 하면 proposed만 달라진다.
- 묶음 크기는 결과를 바꾸지 않는다. 센서가 인과적(6단계 3.5절)이고 상태 8개를 넘기기 때문이다.

## 8. 은닉 특징 + FiLM (8단계, `context = True`)

### 8.1 정규화

```text
x_g = (hg − gmean) / gscale              240
x_m = (hm − mmean) / mscale              192
```

- `gmean, gscale, mmean, mscale`은 이득망의 버퍼다. 특징 없는 체크포인트에서는 0과 1이고, PROPOSED에는 9단계에서 구한 값이 들어 있다.
- **BEE의 값은 `study.refit_context`가 구한다.** 센서 사전학습 뒤, TRAIN에서 고르게 고른 64창의 60–70초(gyro 활성 100표본, Mag 10표본씩)로 구한다.

```text
mean = 표본 평균,   std = 모집단 표준편차 (correction 0)
scale = max(std, max(1e-3, 0.05 · √(mean_c E[x_c²])))
```

  - `mean_c E[x_c²]`: 채널마다 제곱 평균을 구해 채널 전체로 평균한 값. 그 제곱근이 특징 전체의 RMS다. 그 5%가 바닥값이다.
  - BNO 600s PROPOSED: Mag 192채널 중 104개가 바닥값 0.01595이고(ReLU가 늘 0인 채널), gyro 240채널은 최소 0.01016(1개)이다.
- `af_core.Gain.context_fit`(표준편차 < 1e-6이면 1)은 GRACE-FO 경로라 BEE 학습에서 쓰이지 않는다.

### 8.2 bounded

```text
bounded(u) = tanh( u / √(1 + mean(u²)) )          mean은 마지막 축(8개)
```

- `u`: 투영 결과 8차원. 8개의 제곱 평균으로 크기를 줄인 뒤 tanh로 (−1, 1)에 가둔다. 원본 `model.bounded_feature`.

### 8.3 투영

```text
z_g = bounded( P_g x_g + p_g )           project_g: Linear(240, 8)
z_m = bounded( P_m x_m + p_m )           project_m: Linear(192, 8)
```

- trace의 `projected_gyro = z_g`, `projected_mag = z_m`이다.

### 8.4 조절 (FiLM)

```text
u = M_g z_g + c_g                         mod_g: Linear(8, 960)
v = M_m [z_g, z_m] + c_m                  mod_m: Linear(16, 960), 입력 순서 z_g 다음 z_m
a1 ← (1 + u[:480]) ⊙ a1 + u[480:]
a2 ← (1 + v[:480]) ⊙ a2 + v[480:]
```

- `a1`, `a2`: 5.1절의 첫 Linear 출력(`l1.0`, `l3.0`). FiLM은 이 값과 ReLU **사이**에 들어간다. 그다음 `ReLU → GRU`는 7단계와 같다.
- 항별로 읽으면 앞 480개는 채널마다 곱할 배율에서 1을 뺀 값이고, 뒤 480개는 더할 이동량이다.
- 가지 1은 gyro 특징만, 가지 2는 gyro와 Mag 특징을 함께 받는다.
- 9단계 초기값: `mod_g`, `mod_m`의 weight와 bias가 0이다. 그래서 학습 전에는 u = v = 0이고 FiLM이 효과가 없다. `project_g`, `project_m`은 0이 아니다.

### 8.5 특징을 끄는 게이트 (선택)

`af_core.Gain.update`의 trace 경로에는 `intervention` dict가 있다. `gyro_feature = False`이면 z_g = 0, `mag_feature = False`이면 z_m = 0, `film_bypass = True`이면 u = v = 0이다. 기본 실행에는 쓰이지 않는다. 10단계에서 특징의 효과를 나눠 볼 때 쓸 수 있다.

## 9. 구현 조언 (7–10단계)

### 9.1 특징 플래그를 독립으로 둔다

- 원본에서 특징 켬은 PROPOSED 하나뿐이다.
  - `runner.fresh_models`: `Gain(norm, 11, arm == 'PROPOSED', alpha)`
  - `runner.gain_step`(센서 고정 이득 학습): `assert not g.split.use_context`
  - PROPOSED만 `study.train`(반복 연계 학습)으로 간다.
- 그래서 10단계 5번(특징 켬, 연계 끔)과 6번(특징 끔, 연계 켬)이 패키지에 없다.
- 권장
  - `build_gain(norm, context)`로 만들고, FiLM 모듈(`project_g`, `project_m`, `mod_g`, `mod_m`)은 `context = True`일 때만 만든다. 그래야 세 종류 체크포인트를 모두 strict로 불러온다(꺼졌을 때 키 36개, 켜졌을 때 44개).
  - `context_parameters()`는 꺼졌을 때 빈 목록을 낸다. 이득 단계에서 학습할 파라미터를 `branch_parameters(b) + context_parameters()`로 두면, 끔일 때는 `runner.gain_step`, 켬일 때는 `study.step`의 이득 단계와 같다(`joint_core.frozen`도 이득 단계마다 FiLM을 학습한다). 하나의 이득 단계로 7개 조합을 다 돌릴 수 있다.
  - 특징은 센서 NN의 은닉 상태라서, context = True는 센서 NN이 켜진 조합에서만 뜻이 있다(계획 10단계 의존 관계).
- 원본은 FiLM 모듈을 `torch.random.fork_rng`로 따로 뽑는다(seed + 10000). 그래서 특징 켬·끔에서 나머지 파라미터의 초기값이 같다(10.1절). 내 구현도 이 순서를 지키면 10단계 비교에서 초기값 차이가 섞이지 않는다.

### 9.2 torch, 배치, 기울기

- 전부 torch로 짠다. 9단계는 자세 손실을 GRU와 FiLM, 센서까지 거슬러 미분한다. 측정 갱신 안에서 numpy로 바꾸지 않는다. `torch.no_grad()`는 `run_split` 같은 추론 함수에만 둔다.
- 1단계 쿼터니언은 numpy다. torch판이 따로 필요하다. 원본 `model.py`의 qlog는 `a.clamp_min(1e-15)`로 나눈 뒤 `torch.where`로 작은 각 식을 고른다. `torch.where`는 두 갈래를 모두 계산하므로, clamp가 없으면 0으로 나눈 갈래의 기울기가 NaN이 된다.
- 배치 차원 `(B, ·)`을 둔다. 상태도 `(B, 4)`, `(2, B, 36)`, `(B, 1)`이다.
- `split_advance(gain, state, gyro, mag, B_I, hg, hm)`처럼 10초 묶음 하나를 도는 함수를 두면 9단계에서 그대로 쓴다. 원본 학습은 묶음 사이에서 상태를 `detach`해 넘긴다(`study.step`, `runner.gain_step`).
- 새로 만들 때의 초기값 규칙: `torch.manual_seed(11)` 뒤 원본과 같은 순서로 만든다(`l1`, `hidden1_initial = randn(2,1,36)`, `GRU1`, `l2`, `l3`, `hidden2_initial`, `GRU2`, `l4`). 모두 float32로 만든 뒤 `.double()`로 바꾼다. 그다음 5.3절과 8.4절의 0·단위 초기값을 넣는다.
- 이 PC에서 원본 `Gain(norm, 11, …)`을 새로 만들면 `hidden1_initial` 72개 중 1개가 동봉 체크포인트와 float32 1 ulp(5.96e-8) 다르다. `hidden2_initial`은 같다. 체크포인트를 만든 장비와 torch 난수 경로의 차이로 보인다. 추론은 체크포인트 값을 쓰므로 상관없다.

### 9.3 큰 gyro 바이어스 (ST, BNO)

- Split에는 바이어스 상태가 없다. 그래서 A안(원본 그대로)에서 ST·BNO의 0.5 °/s 바이어스는 Split이 흡수할 수 없다. 동봉 가중치로는 내 데이터에서 ST·BNO가 처음부터 실패한다(10.1절).

## 10. 확인한 사실과 흔한 실수

아래 원본 실험의 창 단위 결과는 `initial="raw60"`으로 시작했을 때의 수치다.

### 10.1 확인한 사실 (2026-11-26)

- venv Python으로 패키지 `run_split`을 부르면 0단계 기준 출력(demo raw_split, frozen, proposed)의 qhat, 보정 배열, trace 9키가 비트 단위로 다시 나온다.
- trace 경로(`Gain.update`)와 빠른 경로(`Native.update`)의 qhat이 비트 단위로 같다. 패키지에서 묶음 크기 10/17/29/60초도 demo qhat이 비트 단위로 같다.
- 이 문서의 식(하네스 안 함수, GRU도 5.2절 식으로 직접 짬): 측정 갱신 한 번이 원본 `Native.update`와 최대 3.3e-16(체크포인트 18개 × 3가지 입력), demo 세 방법 종단이 0단계 기준과 최대 6.1e-15다.
- 체크포인트
  - 이득 state_dict는 특징 없음 36키(파라미터 149,442개), PROPOSED 44키(177,874개)다. 버퍼 8개: `hidden1_initial`, `hidden2_initial`, `mag_scale`, `D`, `gmean`, `gscale`, `mmean`, `mscale`. 키 앞에 `split.`이 붙는다(원본 `Gain`이 `Adapter`를 `split`으로 가짐).
  - 18개 체크포인트의 `hidden1_initial`, `hidden2_initial`이 모두 같고 float32로 만든 값이다.
  - `mag_scale`은 같은 체크포인트 `norm['fieldscale']`과 같다. `D`는 정확히 π/90이다.
  - FiLM 키는 PROPOSED에만 있다. 특징 없는 체크포인트의 `gmean`, `gscale`, `mmean`, `mscale`은 0과 1이다.
- 원본으로 새로 만들 때(9단계): 특징 켬·끔의 공통 파라미터 초기값이 비트 단위로 같다. `mod_g`, `mod_m`은 0, `l2.2.bias = vec(I)`, `l4.2.bias = alpha·vec(I)`다.
- 내 데이터셋(동봉 가중치는 NOISE_ONLY로 학습됨. 수치 비교일 뿐 성능이 아니다). 패키지 Split의 60–600초 자세 오차 RMS, 600초 창 0600·1986·3428:

  | 프로파일 | raw_split | frozen_sensor_split | proposed |
  |---|---|---|---|
  | ST | 114.8–146.5° | 112.8–127.9° | 116.5–151.2° |
  | BNO | 54.6–104.8° | 67.7–138.4° | 89.9–164.1° |
  | MTi | 2.0–5.1° | 3.7–3.9° | 3.4–4.3° |

  3600초 창 0114(60–3600초): ST 109.8°, 84.3°, 97.8°, BNO 117.6°, 103.0°, 100.3°, MTi 6.8°, 5.1°, 4.5°(raw_split, frozen, proposed 순).

- 속도: 원본 Split은 600초 창 하나에 약 2.4초다(센서 포함, 한 방법). 패키지 `run --method all --trace`는 600초 창 하나에 약 19초다(다섯 방법, torch 불러오기 포함).

### 10.2 흔한 실수와 그 크기

독립 구현에 하나씩 넣어 하네스로 잰 값이다. 크기는 demo(90초, 측정 갱신 30번) qhat의 차이(±q 중 작은 쪽의 성분 최대값)다. 성분 차이 1e-2는 대략 1.1°다. 왼쪽부터 raw_split / frozen_sensor_split / proposed.

**측정 갱신 한 번에서 드러나는 것** (7·8 부품에서 잡고, 하네스가 이름까지 알려 준다)

| 실수 | demo qhat 차이 |
|---|---|
| hp에 s 없음 (`body(q, B_I)`) | 1.1 / 0.97 / 1.0 |
| J에 D 없음 | 1.0 / 1.0 / 0.96 |
| dx에 D 없음 | 1.1 / 1.0 / 0.97 |
| 혁신 부호 반대 (`hp − m/s`) | 5.8e-2 / 8.0e-2 / 7.3e-2 |
| `K = G1·J·G2` (Jᵀ 대신 J) | 5.8e-2 / 8.0e-2 / 7.3e-2 |
| `K = G2·Jᵀ·G1` (순서 반대) | 1.2e-2 / 1.4e-2 / 1.4e-2 |
| G를 열 우선으로 (전치) | 1.2e-2 / 1.6e-2 / 1.9e-2 |
| 왼쪽 주입 `Exp(dx) ⊗ q⁻` | 5.3e-3 / 1.1e-2 / 1.2e-2 |
| 자세 차분 기준 반대 (`pq⁻¹ ⊗ q⁻`) | 1.4e-5 / 5.9e-5 / 5.9e-5 |
| vec(J)를 열 우선으로 | 1.3e-5 / 2.0e-5 / 4.6e-5 |
| `count` 갱신 안 함 (차분이 늘 0) | 4.9e-6 / 2.7e-5 / 2.1e-5 |
| `oq = q⁺` (이전 pq 대신) | 3.8e-6 / 2.1e-5 / 9.7e-6 |
| `ppq = q⁺` (q⁻ 대신) | 2.0e-6 / 6.4e-6 / 1.8e-5 |
| `pm` 갱신 안 함 | 8.8e-7 / 2.6e-6 / 1.5e-6 |
| 첫 갱신에서 차분을 0으로 두지 않음 | 1.2e-6 / 1.6e-6 / 1.6e-6 |
| Δm에 s 없음 | 7.6e-7 / 3.4e-6 / 7.3e-7 |

- J는 반대칭(`Jᵀ = −J`)이라 `G1·J·G2`는 이득의 부호만 바꾼다. 그래서 qhat은 혁신 부호 반대와 같다. 하네스는 GRU hidden(혁신은 f2에 들어감)과 이득 기록으로 둘을 구별한다.
- 차분·상태 쪽 실수는 qhat 차이가 1e-6–1e-5로 작다. 동봉 가중치에서 f1·f2의 차분 성분이 이득에 주는 영향이 작기 때문이다. 9단계에서 학습하면 커질 수 있으니 작다고 넘기지 않는다.

**8단계 FiLM에서만 드러나는 것** (proposed만 달라짐, 8 부품·8 묶음에서 잡음)

| 실수 | demo proposed qhat 차이 |
|---|---|
| FiLM 배율에 1+ 없음 (`u[:480]·a + u[480:]`) | 4.5e-3 |
| FiLM 없음 (특징을 안 씀) | 1.3e-3 |
| 특징 정규화 없음 | 1.1e-3 |
| FiLM을 ReLU 뒤에 | 6.6e-4 |
| 측정 갱신의 hg를 그 초의 첫 gyro 구간(10j)에서 | 7.7e-5 |
| `mod_m` 입력 순서 `[z_m, z_g]` | 4.7e-5 |
| bounded 대신 tanh만 | 4.4e-5 |
| hm을 한 초 앞 것으로 | 1.7e-9 |

**창 하나를 돌릴 때만 드러나는 것** (7·8 묶음에서 잡음)

| 실수 | demo qhat 차이 |
|---|---|
| 전파 dt 0.005 (예전 `forward` 경로) | 2.4e-2 / 1.5e-2 / 1.1e-2 |
| B_I를 한 초 뒤 것으로 | 1.7e-2 / 1.8e-2 / 1.9e-2 |
| 보정 전 raw gyro로 전파 | – / 1.3e-2 / 1.4e-2 |
| GRU hidden 초기값 0 (버퍼 대신) | 8.1e-3 / 5.5e-3 / 7.7e-3 |
| 보정 전 raw Mag로 측정 갱신 | – / 7.1e-3 / 7.6e-3 |
| 60초 뒤 첫 전파 빠짐 | 1.5e-4 / 1.0e-4 / 1.0e-4 |
| 묶음마다 상태를 initial_state로 | demo는 묶음이 하나라 0. 합성 200초에서 묶음 크기만 바꿔도 qhat이 1.2e-3–1.6e-2 달라짐 |
| 묶음마다 GRU hidden만 initial로 | 위와 같음(차분 특징의 영향이 작아서 거의 같은 크기) |
| trace `innovation_uT`에 s를 안 곱함 | qhat 0. trace 상대 0.97 |
| trace `gain_rad_per_uT`에 D를 안 곱함 | qhat 0. trace 상대 28 |

- 수치로 같아서 못 잡는 것: 전파 뒤 정규화 생략(2.6e-16), 사후 자세 정규화 생략(2.2e-16). nn.GRU 대신 5.2절 식을 직접 짜는 것도 반올림 차이만 난다(하네스 안 식이 이렇게 짜서 원본과 3.3e-16).
- 묶음 초기화 두 실수와 trace 두 실수는 잡지만 이름은 알려 주지 않는다. 어느 검사가 실패했는지(묶음 크기, trace 키)로 알 수 있다.

## 11. 하네스 사용법

```powershell
cd C:\Users\Xynus_Main\Downloads\Thesis\my_filter
```

```powershell
.venv\Scripts\python.exe -B checks\check_stage78_split.py
```

```powershell
.venv\Scripts\python.exe -B checks\check_stage78_split.py --stage 7 --no-dataset
```

```powershell
.venv\Scripts\python.exe -B checks\check_stage78_split.py --dataset data\sensor_3600s --n-windows 1
```

- 기본 대상은 `srcs` 아래 `.py` 전부(하위 폴더 포함)다. srcs 안의 파일은 패키지 모듈로 불러오므로 상대 import만 쓰면 된다. srcs 밖의 파일은 `--module 파일.py`로 더한다. 이름이 다르면 `--name 표준이름=내이름`.
- `--stage 7`이면 특징 없는 두 방법만 본다(8단계 코드를 짜기 전).
- 없는 함수는 건너뛴다(SKIP). frozen·proposed의 센서는 6단계 `load_sensor`(없으면 `build_sensor` + strict)로 불러온 내 센서를 쓴다.

| 표준 이름 | 입력 → 출력 | 필요 |
|---|---|---|
| `build_gain(norm, context=False)` | 체크포인트의 norm dict → `torch.nn.Module`. state_dict 키는 원본 `Gain`과 같다(`split.l1.0.weight` …). `split.`이 없으면 하네스가 떼고 불러 본다 | ○ |
| `load_gain(path)` | .pt → strict로 불러 eval로 둔 모듈. context는 체크포인트 키로 정한다 | 권장 |
| `split_initial_state(gain, q60)` | `q60 (B, 4)` → 상태 8개 튜플(6.1절) | ○ (없으면 `gain.initial_state`) |
| `split_update(gain, state, m, B_I, hg, hm)` | 사전 자세가 든 상태, `m`, `B_I (B, 3)` [µT], `hg (B, 240)`, `hm (B, 192)` → 새 상태, 또는 `(새 상태, 기록 dict)` | ○ (없으면 `gain.update`) |
| `split_features(gain, q, m, B_I, ppq, pq, oq, pm, count)` | → `(f1, f2, J, ν)` | 선택 (없으면 `gain.features`) |
| `split_factors(gain, f1, f2, J, h1, h2, hg, hm)` | → `(G1, G2, K, h1, h2)` | 선택 (없으면 `gain.factors`) |
| `split_advance(gain, state, gyro, mag, B_I, hg, hm)` | `gyro (B, 10L, 3)`, `hg (B, 10L, 240)`, `mag`·`B_I (B, L, 3)`, `hm (B, L, 192)`, history 없이 활성 구간만 → `(사후 자세 (B, L, 4), 새 상태)` | 권장 (9단계) |
| `run_split(data, sigmas, gain, sensor=None, chunk_s=30, trace=False)` | data = 패키지 run 입력 5키 dict. sensor = None이면 raw_split → dict(`qhat_wxyz`, `gyro_used_rad_s`, `mag_used_uT`, `trace`, `initial`) | ○ |
| `load_sensor`, `build_sensor` | 6단계 것 | frozen·proposed |
| `to_run_input(window_dir, profile)` | 3단계 것 | 데이터셋 묶음 |

- 기록 dict에 `innovation_normalized`, `gain_normalized`, `correction_rad`, `projected_gyro`, `projected_mag`가 있으면 부품 검사에서 함께 본다.
- `run_split`이 `initial` 인자를 받으면 하네스는 `initial='raw60'`을 넘긴다. 원본과 같은 초기화로 비교하기 위해서다. 사용자 `run_split`의 기본값은 2026-11-26부터 `'direct'`(0초 단위 쿼터니언에서 시작)다.
- `split_features`, `split_factors`라는 이름의 함수라도 첫 인자가 이득망(`gain`, `model`, `net` 등)이 아니면 서명이 다른 것으로 보고 SKIP한다. 같은 값은 측정 갱신 한 번 검사가 본다(2026-11-26 고침).
- `trace`의 키는 6.2절 표와 같은 이름(앞의 `trace_` 없이). `projected_*`는 proposed에서 필수, 특징 없는 두 방법에서는 선택(WARN)이다. `time`, `preceding_segment_dt`, `gyro_available_time`은 선택이다.

**검사 묶음**
- **기준**: 패키지 `run_split`으로 0단계 demo 세 방법이 비트 단위로 나오는지. 이 문서의 식(하네스 안 함수)이 원본 `Native.update`(체크포인트 18개 × 첫 갱신·이후 갱신·배치 3)와, demo 종단이 0단계 기준과 같은지. 체크포인트 사실(FiLM 키, mag_scale, D, 초기 hidden)
- **7 불러오기 / 8 불러오기**: 체크포인트 18개(RAW_SPLIT·FROZEN 12개는 7, PROPOSED 6개는 8)마다 strict 불러오기, 키 집합, 모양·dtype, 값이 체크포인트와 비트 단위로 같은지, eval인지. `build_gain(norm, context)`에서 켬과 끔의 키 차이가 FiLM 8개뿐인지
- **7 부품 / 8 부품**: 18개마다 무작위 상태(첫 갱신, 이후 갱신, 배치 3)에서 측정 갱신 한 번의 새 상태 8개. 틀리면 10.2절 실수 중 어느 것과 같은지 알려 준다. 선택: 특징 f1·f2(블록별), 이득 G1·G2·K. 은닉 특징을 3척도 옮겼을 때 특징 없는 이득은 그대로, PROPOSED는 바뀌는지
- **7 묶음 / 8 묶음**: `run_split`을 demo의 0단계 기준과(q60, 처음 60초, 보정 배열, qhat, trace), 합성 200초(마지막 묶음 20초)에서 패키지 `run_split`과. 묶음 10/17/전체초, 70초 이후 입력을 바꿔도 앞 70초가 그대로인지. 틀리면 묶음·전파 쪽 실수(10.2절)도 이름으로 알려 준다
- **9단계 준비** (WARN): `split_advance` 배치 3·상태 이어 받기, 자동미분 기울기(PROPOSED 파라미터 36개, 상대 1e-9), 새로 만들 때 초기값 규칙, 특징 켬·끔 공통 초기값, PROPOSED 이득 + FROZEN 센서 조합(10단계 5번)
- **데이터셋** (`--dataset`, 기본 `data\sensor_600s`): 창 3개 × 3 프로파일을 패키지 `run --method all --trace --weights-set <창 길이>`(동시 3개)의 세 Split 방법과 비교. 패키지 결과의 참값 오차를 참고로 보인다
- **공통·패키지**: 입력(배열, 상태 튜플)을 바꾸지 않는지, 출력 float64, 호출 뒤 자동미분 모드가 그대로인지(WARN), original_core SHA-256 18개, models\inference SHA-256 24개, 새 `__pycache__`

**허용 오차** (기본 1e-10, `--tol`)

| 값 | 오차 |
|---|---|
| 쿼터니언(q, ppq, pq, oq, qhat, qprior, qpost) | ±q 중 작은 쪽의 성분 최대 차이 |
| GRU hidden, count | 절대 차이 |
| pm, 보정 배열, 혁신, 자세 갱신량, projected | 차이의 최대값 / 기준 최대 크기 |
| 이득 K | 측정 갱신마다 차이의 최대값 / 그 K의 최대 크기 |
| 자동미분 기울기 | 파라미터마다 상대 1e-9 (WARN) |

**옵션**: `--stage 7|8|all`, `--dataset 폴더`, `--windows 600,1986`, `--n-windows`, `--profiles`, `--jobs`, `--no-dataset`, `--verbose`, `--out 파일`, `--tol`, `--seed`

**판정 줄**: "7단계 통과"(7 불러오기·7 부품·7 묶음에 실패 없음), "raw_split 완성", "frozen_sensor_split 완성"(데이터셋까지 실패 없음), "8단계 통과", "proposed 완성"

**하네스 자체 확인** (2026-11-26, 이 PC)
- 원본 모듈을 표준 이름으로 감싼 모듈: 600초 데이터셋 9창까지 모두 통과(PASS 138, 오차 0), 약 150초. `--no-dataset`이면 약 30초(PASS 111)
- 노트대로 독립으로 짠 구현(스크래치, srcs 아님. 쿼터니언과 특징·갱신식은 직접, Linear·GRU는 nn 모듈): 600초 데이터셋까지 PASS 138, FAIL 0, 판정 "7단계 통과; raw_split 완성; frozen_sensor_split 완성; 8단계 통과; proposed 완성". demo와 데이터셋 9창 × 3 방법의 qhat·trace가 원본과 비트 단위로 같았다. 3600초 데이터셋(`--n-windows 1`, 창 0114)도 PASS 120, FAIL 0, 비트 단위로 같다. 600초 창 하나에 방법당 약 1.7초, 3600초 창은 약 15초
- 일부러 넣은 실수 36개(10.2절): 34개를 잡고 30개는 이름까지 알려 준다. 못 잡는 2개는 수치로 같은 것이다. FiLM 실수 8개는 "7단계 통과"를 그대로 두고 "8단계 통과"만 뺀다
- 지금 `srcs`(7·8단계 코드 없음): PASS 12, SKIP 3, 판정 "아직 아님. 없는 필수 함수: build_gain, split_initial_state, split_update, run_split"
- 패키지 original_core SHA-256 18개, models\inference 24개, 새 `__pycache__` 없음을 시작과 끝에 확인한다. 데이터셋은 읽기만 한다
