# RSS 2027 실험 개요

작성: 2026-12-03. 실험 결과는 `docs/results_1201_1203.md`에 따로 정리되어 있다.

## 1. 목적

논문 질문: **현재 월드 모델이 로봇 정책 평가와 정책 학습에서 실제 환경을 얼마나 대신할 수 있는가?**

이 질문에 답하려면 실제 환경에서 두 가지가 필요하다.
- **통제된 정답(ground truth)**: 같은 정책을 고정된 장면에서 반복 평가한 결과
- **다양한 학습 데이터**: 성공과 실패가 섞인 여러 품질의 정책 경험

사람 없이 돌아가는 실제 로봇 셀(RealityCheck, 원고의 `\bench{}`)에서 실제 RL을 돌려 두 가지를 함께 만든다.

### 질문 4개

| | 질문 | 무엇을 비교하나 |
|---|---|---|
| Q1 | 플랫폼이 믿을 만한가 | 같은 셀에서 같은 체크포인트를 다시 평가한 결과 (같은 시간대, 낮 vs 밤) |
| Q2 | 월드 모델이 정책 순위를 맞히나 | 월드 모델 안의 성공률 vs 실제 성공률 (Pearson r, Spearman ρ, MMRV), ID/OOD, 데이터 규모별 |
| Q3 | 월드 모델 안에서 RL하면 실제로도 좋아지나 | 예측 향상 Δ̂, 실제 향상 Δ, 실제 RL의 향상 Δ\* |
| Q4 | 어떤 오프라인 지표가 Q2/Q3를 예측하나 | 학습 loss, PSNR, SSIM, LPIPS, FVD, 결과 일치도 |

현재 결정 (12-03 기준):
- Q1의 기준(reference)은 **같은 셀 재평가**다. 월드 모델 결과도 이 값과 비교한다.
- J(성공률)는 **셀별**로 보고한다.
- 두 셀 간 일관성은 **따로 빼 두었다**. 지금은 OOD 조건으로도 쓰지 않는다.
- Δ\*는 두 셀 런의 평균이다 (12-02 결정).

## 2. 셀 (하드웨어)

- 셀 2개: **cell-01, cell-03**. 같게 만들었지만 완전히 같지는 않다.
- 각 셀 구성:
  - SO-101 팔 (LeRobot 스택)
  - 모터 레일 위의 버튼 보드
  - 카메라 3개: top (모터 pan/tilt), front, wrist
  - 조명 장치
- 과제: 보드의 **초록 버튼을 30초 안에 누르기**.
  - 성공 판정: 보드가 버튼 눌림을 직접 감지한다 (하드웨어 라벨).
  - 에피소드 끝: 성공, 30초 시간 초과, 또는 안전 정지(모터 과전류). 안전 정지는 실패로 센다.
- 셀은 매 에피소드 뒤 팔을 리셋하고, 레일·조명·카메라를 다음 장면으로 옮긴다. 사람이 필요 없다.

### 셀 정렬 (12-01)

| 항목 | 차이 |
|---|---|
| top 카메라, 기본 설정 | 47 px, 10.5° (426×240 기준) |
| top 카메라, 셀별 aim 적용 후 | 8.5 px, 1.1° |
| front 카메라 | 3–4 px, 1° 미만 |
| 시작 관절 | 손목(wrist_flex, roll) 최대 약 8° |
| 밝기 | 약 10 (gray level) |

- 셀별 aim: cell-03 `top.tilt=0.1661`, cell-01 `top.pan=0.405, top.tilt=0.175`
- 설정 파일: `tools/collect2027/state/align.env`

## 3. 장면과 평가 프로토콜

| 장면 | 레일 | 조명 | top 틸트 |
|---|---|---|---|
| ID (= 학습) | 셀 기본 위치 주변에서 뽑음: 평균 0.56, 범위 0.52–0.60 (두 셀 동일) | 30% | 셀별 aim |
| OOD | 0.60–0.65 또는 0.75–0.80 | seed마다 절반은 40%, 나머지 절반은 20% | aim + 0.1358 |

- ID 레일은 원래 0.65–0.75로 의도했지만, 실제로는 셀 기본 위치(약 0.56) 주변에서 뽑혔다 (c27 학습과 Q1 평가 기록 기준, 12-03 확인). 원고는 실제 값에 맞춘다.
  - 그래서 OOD 아래쪽(0.60–0.65)은 ID 범위 바로 옆이고, OOD 위쪽(0.75–0.80)은 ID에서 멀다.
- 장면은 seed로 정한다. 같은 seed면 모든 정책이 같은 장면에서 평가된다.
- 평가할 때는 탐색 노이즈를 끈다.
- 평가당 횟수:
  - 수집 런 평가 (계획): seed 2027, ID 60 + OOD 60
  - Q1 Stage 1 평가 (실제로 돌린 것): seed 2027, ID 30 + OOD 30
  - 정답용 평가 (계획): seed 1111/2222/3333 각 20회, ID 60 + OOD 60
- 낮/밤은 런던 시간 기준이다. 낮 06:00–18:00, 밤 18:00–06:00.

## 4. 알고리즘과 베이스 정책

| 알고리즘 | 베이스 | 학습 방식 |
|---|---|---|
| DSRL | π0.5 (태스크 데모로 파인튜닝) | 고정된 π0.5의 입력 노이즈를 고르는 정책을 SAC로 학습 |
| RLT | π0.5 | RL 토큰으로 action chunk에 잔차 보정 (TD3, residual scale 0.1, BC 페널티) |
| Iterative BC | DiT (데모 39개, 20k step, DDIM) | 자기 성공 에피소드와 데모를 50:50으로 섞어 다시 학습 |

공통 설정:
- 보상: sparse (성공 = 1)
- 학습은 ID 장면에서만 하고, 탐색 노이즈를 켠다 (DSRL은 exploration scale 0.5).
- 체크포인트는 100 에피소드마다 저장한다.

## 5. 실험 계획

### 5.1 수집 런 (월드 모델 학습 데이터)
- 3 알고리즘 × 2 셀 × 낮/밤 = **12 런**, seed 2027
- 각 런은 자기 시간대가 시작할 때 베이스 정책에서 시작한다.
- 런이 끝나는 조건 (먼저 오는 것):
  - 시간대가 끝남
  - 그 시간대의 성공 250개와 실패 250개가 찬 뒤 첫 체크포인트
  - 1,000 에피소드
- 데이터셋: 알고리즘 × 셀 × 시간대 × 성공/실패 = 24 bin. bin마다 학습 에피소드 250개, 평가 에피소드 250개 → 학습 6,000 + 평가 6,000 = 12,000 에피소드
- 모든 체크포인트를 두 셀 × 낮/밤으로 평가한다 (60 + 60).

### 5.2 정답용 런 (월드 모델이 절대 보지 않음)
- 3 알고리즘 × 2 셀 × seed 1111/2222/3333 = **18 런**, 런당 400 에피소드
- 체크포인트 4개씩 → 정책 집합 Π = **72개**
- 각 정책과 베이스 정책 2개(π0.5, DiT)를 두 셀에서 ID 60 + OOD 60으로 평가한다.

### 5.3 월드 모델
- Cosmos를 action-conditioned 월드 모델로 파인튜닝한다.
- 데이터 규모 5단계: 500 / 1,500 / 4,500 / 9,000 / 12,000 에피소드 (중첩 부분집합, bin 균형 유지)
- 상상한 에피소드의 성공은 별도 성공 판정기 D가 판정한다 (Haibo 담당).
- Q3: 3 알고리즘 × seed 3개 × 규모 5단계 = 45 런. 각 런 400 에피소드, 체크포인트 4개 모두 두 셀에 배포해 ID 60 + OOD 60으로 평가한다.

### 5.4 Q1 Stage 1 (축소안, 12-02 결정)
- 정책 목록: `tools/collect2027/state/q1_tasks.txt`
  - DiT base
  - DSRL c03-day ep100
  - DSRL 밤 런 c01/c03의 ep100/400/800
  - 같은 셀 재평가용 3개: c01 ep400, c03 ep400, c03-day ep100
- 각 정책 × 셀 2개 × 낮/밤, ID 30 + OOD 30, seed 2027

## 6. 진행 상황 (12-03 기준)

| 항목 | 상태 |
|---|---|
| 셀 정렬 | 완료 |
| DSRL 수집 런 4개 | 완료. 3,167 에피소드 (성공 2,250 / 실패 917) |
| RLT, DiT 수집 런 8개 | 시작 안 함 (`state/STOP`) |
| Q1 낮 평가 | 정책 7개 × 셀 2개 완료. 영상은 1개 정책만 있음 |
| Q1 밤 평가 | 디스크 고장으로 중단. DiT base와 c03-day ep100(cell-03)만 완료 |
| 같은 셀 재평가 | 시작 안 함 |
| 정답용 런, 월드 모델 | 시작 안 함 |
| cell-01 낮 실패 보충 (112 에피소드) | 실행 안 함 (`topup_c01_day.sh`) |

원고와 그림 (12-03):
- **원고 기준**: Overleaf에서 받은 `paper/Real_World_RL_Benchmark_RSS_2027 (6).zip`. `paper/src`가 이 zip 내용 그대로다.
  - 디스크 고장 뒤 복구했던 이전 원고는 `paper/backup/src-recovered-20261203`에 있다.
- **Stage 1 수정안**: `paper/stage1_edits.md` (파일별 찾기 → 바꾸기). Overleaf에는 아직 반영되지 않았다.
  - 담은 내용: 두 셀 일관성 빼기, 같은 셀 재평가 추가, 기준을 같은 셀 재평가로, J를 셀별로
  - 적용한 미리보기: `paper/stage1_preview.pdf` (6쪽, 본문 5쪽)
  - 원고에 결과 숫자는 아직 하나도 없다. 표는 모두 `\tbd`다.
  - 수정안에 넣지 않았지만 두 셀 일관성 표현이 남아 있는 곳:
    - Abstract (Jesse가 쓴 부분)
    - 기여 (1)
    - Q1 섹션 제목
- **학습 곡선 그림**: `paper/figs/`
  - `train_curves.pdf`: 선 4개 (셀 × 낮/밤)
  - `train_curves_by_cell.pdf`: 셀별 패널
  - 공통 조건: 첫 600 에피소드, 100 에피소드 단위, 점은 구간 끝, 범례에 1–600 전체 성공률
  - 범례 값: cell-01 밤 70%, 낮 62%, cell-03 밤 74%, 낮 64%
  - 이 그림은 학습 중 성공률이고, 셀·시간대마다 런이 하나다. 그림에서는 셀 간 차이(2–4%p)보다 낮/밤 차이(8–10%p)가 크게 보여서, Stage 1 원고에 넣을지는 보류했다.
  - cell-03 낮 런은 rollout 기록이 유실되어 learner 로그로 셌다 (762 에피소드, 510 성공).

알려진 문제:
- **DiT base 0/30** (두 셀, ID/OOD): 성공이 없으면 iterative BC가 시작하지 못한다. 시작 체크포인트를 정해야 한다.
- **π0.5 base 평가 (`--base-only`) 버그**: 장면이 두 번씩 돌고 ID/OOD 라벨이 없다. 고쳐야 Δ를 계산할 수 있다.
- **성공 후 0.5초 녹화와 `press_frame` 라벨**: 수집 코드에만 반영되어 있다. 새 셀 이미지가 필요하다. 지금까지의 c27 데이터와 Q1 영상에는 없다.
- **낮/밤 학습 차이**: 첫 600 에피소드 기준 밤 런이 8–10%p 높다. 원인은 모른다 (런 간 차이, 실행 순서, 낮 환경 중 하나로 추정).

## 7. 소프트웨어 구성

```
셀 (actor, Armnet 이미지)  ──Tailscale funnel(TLS, gRPC)──  snoopy1 (Slurm GPU job)
                                                         ├─ policy server (π0.5 / DiT)
                                                         └─ learner (DSRL/RLT/BC)
```

- **셀**에서는 actor만 돈다. 코드가 actor 이미지에 들어 있으므로, 코드를 바꾸면 이미지를 다시 빌드해야 한다.
  - 마지막 이미지: `armnet-6f684223eab2` (11-26)
- **policy server와 learner**는 GPU 서버에서 Slurm job으로 돈다 (`--qos=scavenger --no-requeue`).
- 셀과의 연결 (Tailscale funnel 443 → front 포트):

  | 셀 | funnel 노드 | front | policy | learner | 비고 |
  |---|---|---|---|---|---|
  | cell-01 | 1 | 20051 | 20052 | 20053 | |
  | cell-03 | 2 | 20061 | 20062 | 20063 | `RLT_POLICY_INSTANCE=20062b` |

- 녹화: HF `AutoRLBench` 조직에 **public** 데이터셋으로 올린다 (`RECORD=1 RECORD_PUBLIC=1`). private 용량이 차서 실패한 적이 있다.

### 코드 위치

| 무엇 | 위치 |
|---|---|
| 수집 코드 | `/scr/hyeonhoo/code/armnet-rlt-collect` (브랜치 feat/collect-2027, feat/paper-runs에서 분기) |
| 수집 파이프라인 | `/scr/hyeonhoo/code/armnet-rlt/tools/collect2027/` |
| 설정 | `tools/collect2027/env.sh` → `tools/paper-runs-env.sh` → `tools/test-public-env.sh` |

`armnet-rlt-collect`의 상태:
- git이 디스크 고장으로 깨져 있다 (`bad object HEAD`).
- press-frame 변경이 작업 파일에만 있다. 원래 커밋(e79dac1)의 패치를 `docs/press-frame.patch`에 두었다. 옮길 때 GitHub에서 새로 받은 코드에 `patch -p1 --fuzz=3`으로 다시 적용해야 한다.

`tools/collect2027/`의 스크립트:

| 스크립트 | 역할 |
|---|---|
| `pipeline.sh` | 셀별로 DSRL 밤 → DSRL 낮 → RLT 밤 → RLT 낮 → DiT 밤 → DiT 낮 순서로 런을 돌리고, 끝나면 `eval_loop.sh` 실행 |
| `eval_loop.sh` | 모든 체크포인트를 낮/밤 평가 |
| `q1_eval.sh`, `q1_run.sh` | Q1 평가 |
| `topup_c01_day.sh` | cell-01 낮 실패 보충 |
| `align.py`, `shot.sh`, `aimcheck*` | 셀 정렬 촬영과 확인 |
| `bins.py` | 시간대 × 성공/실패 카운트 |

- `q1_eval.sh`, `q1_run.sh`, `topup_c01_day.sh`는 디스크 고장으로 원래 위치에서 사라졌다. 복구본이 `recovered/tools/collect2027/`에 있다.
- 실행: `systemd-run --user`로 돌리고, PATH와 HOME을 넘겨야 한다. 사용법은 각 스크립트 첫 줄에 있다.
- 멈추기: `state/STOP` (수집), `state/STOP-Q1` (Q1)

### 데이터 위치 (`/scr/hyeonhoo/code/armnet-rlt/experiment-data/`)

| 무엇 | 경로 |
|---|---|
| π0.5 베이스 | `openpi/` (19G) |
| RL 토큰 | `rl_token/` (2G) |
| DiT 베이스 | `dit/demo-multi_task_dit-s20000/checkpoints/020000/pretrained_model` (`last` 경로는 평가 스크립트가 거부함) |
| c27 런 체크포인트, rollout 기록 | `tasks/pi05_rlt_busybox_multitask_singlearm_minmax/rlt_checkpoints/c27-*` |
| 평가용 frozen actor | `tasks/.../frozen/` |
| Q1 결과 | `eval/q1-*`, `eval/q1-day-novideo/` |
| 런 로그 | `logs/c27-*` (learner 로그에 에피소드별 결과가 있음) |

## 8. 새 곳에서 다시 시작할 때 필요한 것

1. 코드를 GitHub에서 받고 press-frame 패치를 적용한다.
2. `uv sync --frozen`으로 Python 환경을 만든다.
   - `UV_BUILD_CONSTRAINT`에 `packaging==24.2`를 지정한다.
3. 수집 코드 폴더에 `.env`를 둔다 (Armnet API 키, HF 토큰 등). 사람이 직접 넣는다.
4. 새 actor 이미지를 빌드하고 `IMAGE_REF`에 넣는다. `RECORD_REPO=AutoRLBench/armnet`.
5. Tailscale funnel 두 개를 열고 포트를 맞춘다. 셀 쪽 주소를 바꿔야 할 수 있다.
6. 스크립트 안의 경로(`/scr/hyeonhoo/...`)와 Slurm/systemd 부분을 새 환경에 맞게 고친다.
7. 위 7절의 데이터를 옮긴다. 예전 실험 데이터(`act*`, `lerobot-sbc`, `smolvla`, `diffusion`)는 필요 없다.
