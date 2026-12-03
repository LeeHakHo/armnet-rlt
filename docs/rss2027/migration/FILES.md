# 옮길 파일 목록

기준 경로: `/scr/hyeonhoo/code`. 새 곳에서도 같은 상대 경로로 둔다.
복사: `docs/migration/copy_data.sh <dest>` (dry run) → `docs/migration/copy_data.sh <dest> --go`
합계: 약 34 GB, 파일 약 1,450개 (12-03 dry run 기준).

## 옮기는 방법
- **코드**: GitHub 브랜치로 옮긴다 (아래 "코드" 절).
- **체크포인트와 결과**: rsync로 옮긴다. 너무 커서 GitHub에 올릴 수 없다.
- 스크립트는 코드도 함께 복사한다. 브랜치 작업이 늦어져도 잃지 않기 위해서다.

## 코드

| 경로 | 크기 | 비고 |
|---|---|---|
| `armnet-rlt-collect/` (src, scripts, tests, plugins, third_party, pyproject.toml, uv.lock, Dockerfile.actor 등) | 약 8 MB | 0.5초 녹화(press-frame)와 `freeze_rlt` 재사용 변경 포함. git이 깨져 있고, 브랜치 커밋 f4c2c54도 없어짐 |
| `armnet-rlt/tools/collect2027/` | 0.8 MB | pipeline, eval_loop, align, bins, env.sh, state, logs |
| `armnet-rlt/recovered/tools/collect2027/` | 작음 | `q1_eval.sh`, `q1_run.sh`, `topup_c01_day.sh` 복구본 (원래 위치에는 없음) |
| `armnet-rlt/tools/paper-runs-env.sh` | 작음 | IMAGE_REF, 포트 |
| `armnet-rlt/docs/press-frame.patch` | 작음 | 원래 커밋 e79dac1 |

## 모델과 데이터

| 경로 | 크기 | 용도 |
|---|---|---|
| `armnet-rlt-collect/checkpoints/pi05_rltoken` | 5.3 GB | π0.5 베이스 + RL 토큰 (DSRL, RLT) |
| `armnet-rlt/experiment-data/dit/demo-multi_task_dit-s20000` | 5.3 GB | DiT 베이스 (iterative BC) |
| `armnet-rlt/experiment-data/rl_token/dit-s20000` | 0.65 GB | DiT용 RL 토큰 |
| `.../tasks/pi05_rlt_busybox_multitask_singlearm_minmax/rlt_checkpoints/c27-dsrl-{c01,c03,c01-day,c03-day}` | 19 GB | c27 DSRL 런 (체크포인트, replay buffer, rollout 기록) |
| `.../tasks/pi05_rlt_busybox_multitask_singlearm_minmax/frozen` | 1.5 GB | 평가용 frozen actor |
| `armnet-rlt/experiment-data/eval/q1-*` | 약 0.1 GB | Q1 결과와 에피소드별 로그 |
| `armnet-rlt/experiment-data/logs/c27-*` | 52 MB | 런 로그 (learner 로그에 에피소드별 결과가 있음) |

## 문서와 원고
`armnet-rlt/paper/`, `armnet-rlt/docs/experiment_overview.md`, `armnet-rlt/docs/results_1201_1203.md`, `armnet-rlt/docs/migration/`

## 옮기지 않는 것
- `.env`, TLS 인증서: 사람이 새로 넣는다.
- `.venv`: 새 곳에서 `uv sync --frozen`으로 다시 만든다.
- `.git`: GitHub에서 새로 받는다.
- 예전 실험 데이터: `experiment-data/{act,act-sbc,act-gmm,lerobot-sbc,smolvla,diffusion,openpi}`, `dit/` 안의 다른 런 (약 300 GB)
- HF에 있는 영상과 데모 데이터셋: 이미 원격에 있다.

## 없어진 파일 (디스크 고장)
- **`armnet-rlt/tools/test-public-env.sh`**: `env.sh` → `paper-runs-env.sh`가 이 파일을 불러온다. 지금 상태로는 수집·평가 스크립트가 돌지 않는다.
  - 대화 기록에서 복구할 수 있다. 다만 인증 관련 값이 들어 있을 수 있어서, 복구 여부는 사람이 정한다.
- **`experiment-data/rl_token/pi05_busybox_norm_stats.npz`**: `scripts/run.sh`의 π0.5 BC 경로가 쓴다. DSRL/RLT 수집에는 안 쓰는 것으로 보인다 (확인 필요).
- **브랜치 커밋**: `feat/collect-2027` (f4c2c54) 커밋 객체가 없어졌다. 작업 파일만 남아 있다.
- **원격 저장소 설정**: 메인 저장소의 `origin`이 없어졌다. GitHub 주소를 다시 넣어야 한다.
