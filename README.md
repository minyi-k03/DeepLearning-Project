# Layer Fusion Study — ModernBERT-base (Track A)

고정된 `ModernBERT-base`의 여러 층 표현(임베딩 벡터 1개 + 22개 층 = 23개 층 벡터)을 어떻게 결합하느냐에 따라 분류 오차율이 어떻게 달라지는지 검증하는 심층학습 기말 프로젝트 저장소입니다.

- 최종 보고서: [`docs/report/project-report.pdf`](docs/report/project-report.pdf) (원본 [`project-report.md`](docs/report/project-report.md), [`project-report.docx`](docs/report/project-report.docx)) · 판정 보고서: [`docs/report/final-report.pdf`](docs/report/final-report.pdf)
- 발표 자료: [`docs/presentation/`](docs/presentation/)
- 요구사항·계약: [`docs/SPEC.md`](docs/SPEC.md) · 용어: [`GLOSSARY.md`](GLOSSARY.md) · 설계 결정: [`docs/adr/`](docs/adr/) · 작업 계획·진행 기록: [`docs/03-plan.md`](docs/03-plan.md)

## 역할 분담
- **모델 담당 (고용민)**: 결합 방식(`B0`, `F1`~`F4`, `B0+`), 층별 정규화, 분류기, 가설 판정·분석
- **인프라 담당 (차가원)**: 서버 환경, 층 벡터 추출·캐시, 순차 실행 대기열, 실행 기록 관리

## 모델 구조
```text
문서 ─▶ ModernBERT-base (기본: 고정) ─▶ 23개 층 벡터 (층마다 토큰 평균, 특수 토큰 포함)
     ─▶ 층별 LayerNorm (파라미터 없음) ─▶ 결합 방식 ─▶ 선형 분류기 ─▶ 예측
```

| 결합 방식 | 내용 |
| --- | --- |
| **B0** | 마지막 층 벡터만 사용 (기준선) |
| **F1** | 23개 층 벡터 균등 평균 |
| **F2** | 층마다 학습되는 가중치 1개, softmax로 합 1 (데이터셋 전체에 하나) |
| **F3** | 마지막 4개 층(19–22층) 이어붙이기 |
| **F4** | 문서마다 층 가중치를 만드는 게이트 `Linear(768 → 23)` + softmax |
| **B0+** | 마지막 층 + ReLU MLP (은닉 26/25). 학습 파라미터 수를 F4와 맞춘 대조군 |

구현: [`src/layer_fusion/fusion.py`](src/layer_fusion/fusion.py). 파인튜닝 조건(H3)은 같은 구조에서 백본까지 함께 학습합니다([`finetune.py`](src/layer_fusion/finetune.py)).

## 폴더 구조
```text
├── configs/
│   ├── experiment_matrix.yaml # 실험 행렬: 데이터셋 × 조건 × 결합 방식 × 시드, 재현 트랙 설정
│   ├── week1_env.yaml         # 백본·런타임 고정값, 학습 예산(하이퍼파라미터)
│   └── decision_rules.yaml    # 가설 판정 규칙 (결과 보기 전 11/25 고정, status: locked)
├── src/layer_fusion/          # 핵심 패키지
│   ├── data.py / inputs.py    #   데이터 로드, 튜닝 분할, 소량 표본, 토큰화·자르기(L128/L512/Lfull)
│   ├── extraction.py / cache_build.py  # 23개 층 벡터 추출·캐시 저장
│   ├── fusion.py              #   층별 정규화 + 결합 방식(B0~F4, B0+)
│   ├── training.py / finetune.py      # 학습 루프(학습률 선택·조기 종료), 파인튜닝
│   ├── runner.py / run_queue.py       # 실행 1회 → 결과 레코드, 순차 대기열
│   ├── reproduction.py        #   재현 트랙(논문 설정 파인튜닝)
│   ├── judgment.py            #   가설 판정 (McNemar·부호 검정)
│   └── reporting.py           #   결과표·그림
├── scripts/                   # 실행 진입점 (아래 "실험 재현 순서")
├── tests/                     # 단위 테스트, Seam 테스트 (CPU)
├── docs/                      # SPEC, ADR, 계획, 측정값, 보고서, 발표 자료
├── data/cache/                # 층 벡터 캐시 (git 제외, 스크립트로 생성)
└── results/                   # 실행 레코드·판정 산출물 (git 제외)
```

## 데이터셋
원본 데이터는 저장소에 넣지 않습니다. 스크립트가 처음 실행될 때 Hugging Face Hub에서 자동으로 내려받습니다(`--data-dir`로 저장 위치 지정 가능).

| 데이터셋 | Hugging Face 경로 | 학습 | 평가 | 클래스 |
| --- | --- | --- | --- | --- |
| MNLI | [`nyu-mll/glue`](https://huggingface.co/datasets/nyu-mll/glue) (`mnli`) | train | validation_matched + validation_mismatched | 3 |
| SST-2 | [`nyu-mll/glue`](https://huggingface.co/datasets/nyu-mll/glue) (`sst2`) | train | validation | 2 |
| IMDB | [`stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb) | train | test (검증 분할이 없음) | 2 |

전처리 ([`data.py`](src/layer_fusion/data.py), [`inputs.py`](src/layer_fusion/inputs.py)):
- **튜닝 분할**: 학습셋의 10%를 떼어 학습률 선택·조기 종료에만 씁니다. 평가셋은 모델 선택에 쓰지 않습니다.
- **소량 조건**(MNLI, H2): 클래스당 1,000건을 시드별로 뽑습니다.
- **IMDB 입력 길이**: L128(앞 32 + 뒤 94 토큰), L512, Lfull(상한 4,096, IMDB 최대 3,270토큰이라 잘리는 문서 없음). 측정값: [`docs/measurements/imdb_length_check.json`](docs/measurements/imdb_length_check.json).
- **층 벡터 캐시**: 백본을 고정하는 조건은 층 벡터를 한 번만 추출해 float16으로 저장하고, 모든 결합 방식·시드가 같은 캐시를 씁니다. 캐시 5개 전체 추출 시간은 439.69초(RTX 5090)입니다.

## 주요 하이퍼파라미터
모든 결합 방식에 같은 튜닝 예산을 씁니다(ADR 0007). 값의 원본은 [`configs/week1_env.yaml`](configs/week1_env.yaml) `training_budget`과 [`configs/experiment_matrix.yaml`](configs/experiment_matrix.yaml)입니다.

| 항목 | 값 |
| --- | --- |
| 백본 | `answerdotai/ModernBERT-base` (22층, hidden 768), attention `sdpa`, `torch.compile` 끔 |
| 학습률 후보 (백본 고정) | 1e-4, 1e-3, 1e-2 — 튜닝 분할 오차율로 선택 |
| 학습률 후보 (파인튜닝) | 2e-5, 5e-5, 8e-5 |
| 최대 에폭 / 조기 종료 | 40 / patience 3 (튜닝 분할 기준, 최적 에폭으로 되돌림) |
| 배치 크기 | 32 |
| 옵티마이저 / 손실 | AdamW, 가중치 감쇠 0.01(2차원 이상 가중치만, F2·F4 층 가중치 파라미터는 0) / cross-entropy |
| 시드 | 핵심 비교(MNLI 고정 전체, IMDB 길이) 0–4, 나머지·파인튜닝 0–2 |
| 캐시 정밀도 | float16 |
| 재현 트랙 (논문 설정) | MNLI lr 5e-5·감쇠 5e-6·1에폭, SST-2 lr 8e-5·감쇠 1e-5·2에폭, 배치 32, warmup 0.06, linear 스케줄러 |

## 설치 및 검증 (로컬 CPU)
**Python 3.11**을 사용합니다(CI와 동일, `.python-version`). 3.13 이상은 torch 등 일부 패키지 호환을 보장하지 않습니다.

```bash
python3.11 -m venv .venv             # Windows(python.org 설치)에서 안 되면: py -3.11 -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.lock     # 정확한 버전으로 잠근 목록 (requirements.txt는 버전 범위)
pip install -e . --no-deps
python scripts/verify.py             # [verify] ALL PASSED 가 나오면 완료 (문법·lint·pytest)
```

- `requirements.txt`는 버전 범위(사람이 고치는 파일), `requirements.lock`은 정확한 버전(생성 파일)입니다. 의존성을 바꿀 때는 `requirements.txt`를 고친 뒤 잠금 파일을 다시 만들고 함께 커밋합니다.
  ```bash
  uv pip compile requirements.txt --universal --python-version 3.11 -o requirements.lock
  ```
- 잠금 파일은 macOS(arm64)·Linux·Windows 공통입니다. GPU 서버에서 CUDA 버전에 맞는 torch가 필요하면 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)의 `--index-url`로 torch만 잠금 파일과 같은 버전으로 다시 설치합니다.

확인된 환경: macOS arm64 / Python 3.11.15 / torch 2.15.0 / transformers 5.23.0 (로컬), RTX 5090 32GB (본 실험).

## 실험 재현 순서
본 실험은 GPU 1장에서 순서대로 실행했습니다. 모든 스크립트는 기존 캐시·레코드·산출물을 덮어쓰지 않고, 이미 있는 실행은 건너뛰므로 중단 후 같은 명령으로 이어서 돌릴 수 있습니다.

**1) 층 벡터 추출** — 캐시 5개 (`data/cache/<데이터셋>[_<입력 설정>]/`)
```bash
python scripts/extract_cache.py --dataset mnli --device cuda
python scripts/extract_cache.py --dataset sst2 --device cuda
python scripts/extract_cache.py --dataset imdb --input-setting L128 --device cuda
python scripts/extract_cache.py --dataset imdb --input-setting L512 --device cuda
python scripts/extract_cache.py --dataset imdb --input-setting Lfull --device cuda
```

**2) 학습·평가 (본 실험)** — 결과 레코드 `results/runs/*.json`
```bash
# 백본 고정 실험 114회 (앞에 --dry-run을 붙이면 실행 순서만 출력)
python scripts/run_queue.py --experiments mnli_frozen_full mnli_frozen_small sst2_frozen_full \
    imdb_frozen_length imdb_frozen_layer_ablation imdb_frozen_lfull_f4
# 파인튜닝(H3): MNLI 고정 전체 결과에서 선정 규칙으로 가장 좋은 결합 방식을 골라 실행
python scripts/run_queue.py --experiments mnli_finetune_full --best-fusion-from results/runs
```
본 실험 대기열은 GPU 잠금(`results/main_queue.lock`)을 잡으므로 동시에 하나만 실행됩니다(ADR 0009). 실행 1회 = 학습률 후보별 학습 → 튜닝 분할로 학습률·에폭 선택 → 평가셋 예측입니다. 결과 레코드에는 오차율, 학습 파라미터 수, 학습 시간, 학습 곡선, 층 가중치와 **문서별 예측**(`predictions`)이 들어 있어, 별도 추론 단계 없이 이 예측으로 판정합니다.

**3) 재현 트랙** — 논문 설정 파인튜닝, 본 실험 표와 분리 (`results/reproduction/`)
```bash
python scripts/run_reproduction.py
```

**4) 가설 판정·결과표** — `results/reports/`
```bash
python scripts/judge_and_report.py --runs-dir results/runs --rules configs/decision_rules.yaml --output-dir results/reports
```

**5) 보고서 그림·PDF**
```bash
python scripts/make_architecture_figure.py
python scripts/make_report_figures.py --runs-dir results/runs --output-dir docs/report/figures
python scripts/make_project_report_figures.py --runs-dir results/runs --output-dir docs/report/figures
python scripts/build_report_pdf.py --overwrite             # 판정 보고서 PDF (Chrome 또는 Edge 필요)
```
그림 스크립트는 이미 있는 그림을 덮어쓰지 않으며, 다시 그리려면 `--overwrite`를 붙입니다.

**GPU 없이 동작 확인 (디버깅 실행)** — 작은 표본 캐시로 CPU에서 1분 안에 끝납니다(모델·데이터 첫 다운로드 시간 제외). 기록은 `debug`로 남고 본 실험 표에 섞이지 않습니다.
```bash
python scripts/extract_cache.py --dataset sst2 --limit 200 --dtype float16
python scripts/run_experiment.py --dataset sst2 --fusion F2 --seed 0 \
    --cache-dir data/cache_debug/sst2_limit200 --output-dir results/debug_runs \
    --lr-candidates 1e-3 --epochs 1 --early-stopping-patience 1 --batch-size 32
```

## 개발 참고 (팀 내부)

### GPU 서버 (연구실 공용, 개발 컨테이너)
GPU 실행(층 벡터 추출, 디버깅 실행, 본 실험, 재현 트랙)은 모두 인프라 담당(차가원)이 연구실 공용 서버 `metis`(RTX 5090 1장, 32GB)에서 했습니다. 판정·보고서 작업은 결과 레코드를 넘겨받아 CPU에서 했습니다. 서버는 다른 연구실 사용자와 함께 쓰므로 자기 계정의 **자기 폴더·자기 컨테이너**만 씁니다. 설정은 `.devcontainer/devcontainer.json`에 있고, 컨테이너 이름은 서버 계정 이름으로 자동으로 붙습니다(`layer-fusion-<계정>`).

처음 한 번 (서버 터미널):
```bash
nvidia-smi                                    # GPU를 누가 쓰고 있는지 확인
mkdir -p ~/.cache/huggingface                 # 모델 가중치 보관 (컨테이너와 공유)
git clone https://github.com/minyi-k03/DeepLearning-Project.git ~/DeepLearning-Project
```
그다음 VS Code(Remote-SSH)에서 **파일 → 폴더 열기 → `~/DeepLearning-Project`** → **F1 → `Dev Containers: Reopen in Container`**. 처음에는 패키지 설치로 10~20분 걸립니다. 컨테이너 안 터미널에서 확인합니다.
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python scripts/verify.py
```

GPU 사용 규칙 (ADR 0009):
- **디버깅 실행**(`run_kind=debug`)은 다른 작업과 동시에 돌려도 되지만 GPU 메모리 32GB를 넘지 않게 합니다.
- **본 실험**(학습 시간을 재는 실행)은 대기열(`run_queue.py`, GPU 잠금)로 한 번에 하나씩 돌리고, 그동안 다른 GPU 작업은 하지 않습니다. 학습 시간 측정이 다른 작업의 영향을 받지 않게 하기 위해서입니다.
- 컨테이너마다 CPU 8코어·메모리 24GB 상한이 걸려 있습니다(서버 20코어·61GB). 넘으면 내 컨테이너 안의 프로세스만 종료됩니다.
- GPU 메모리는 도커로 제한할 수 없습니다. 실행 전에 `nvidia-smi`로 다른 사람의 사용량을 확인합니다.
- 다 쓰면 VS Code 창을 닫거나 `docker stop layer-fusion-$USER`로 컨테이너를 멈춥니다.
- 다른 프로젝트의 컨테이너는 건드리지 않습니다.

### AI 에이전트 규칙과 Skills
공통 규칙은 [`AGENTS.md`](AGENTS.md)에 있습니다. 프로젝트 스킬 원본은 `.agents/skills/`에 두며, `.claude/skills/`는 `scripts/sync_skills.py`로 동기화합니다.
```bash
python scripts/sync_skills.py --check
```
