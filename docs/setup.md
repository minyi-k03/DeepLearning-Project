# 설치·실행 안내

상세 설치 및 실험 재현 안내입니다. 로컬 설치와 검증, 공용 GPU 서버 사용, 데이터와 주요 하이퍼파라미터, 실험 실행 순서, CPU 빠른 확인, Skills 동기화를 다룹니다.

## 1. 설치 및 검증 (로컬 CPU)

Python 3.11을 사용합니다(CI와 동일, `.python-version`). 3.13 이상은 torch 등 일부 패키지 호환을 보장하지 않습니다.

```bash
python3.11 -m venv .venv             # Windows(python.org 설치)에서 안 되면: py -3.11 -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.lock     # 두 사람·GPU 서버가 같은 버전을 쓰도록 잠근 목록
pip install -e . --no-deps
python scripts/verify.py             # [verify] ALL PASSED 가 나오면 완료
```

- `requirements.txt`는 버전 범위(사람이 고치는 파일), `requirements.lock`은 정확한 버전(생성 파일)입니다. 의존성을 바꿀 때는 `requirements.txt`를 고친 뒤 아래 명령으로 잠금 파일을 다시 만들고 함께 커밋합니다.
  ```bash
  uv pip compile requirements.txt --universal --python-version 3.11 -o requirements.lock
  ```
- 잠금 파일은 macOS(arm64)·Linux·Windows 공통입니다. Linux GPU 서버에서 CUDA 버전에 맞는 torch가 필요하면 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)의 `--index-url`로 torch만 잠금 파일과 같은 버전으로 다시 설치합니다.
- `transformers` 버전은 T-02a(1주차 환경 확인)에서 확정한 뒤 `configs/week1_env.yaml`과 잠금 파일에 함께 반영합니다.

확인된 환경 (2026-11-15): macOS arm64 / Python 3.11.15 / torch 2.15.0 (MPS 사용 가능) / transformers 5.23.0. 새 환경에서 잠금 파일로 설치한 뒤 `verify` 통과.

## 2. GPU 서버 (공용, 개발 컨테이너)

연구실 공용 GPU 서버(RTX 5090 1장, 32GB)는 두 사람이 나눠 씁니다. 각자 자기 서버 계정으로 접속해 자기 폴더·자기 컨테이너를 씁니다. 설정은 `.devcontainer/devcontainer.json` 하나를 같이 쓰고, 컨테이너 이름은 서버 계정 이름으로 자동으로 붙습니다(`layer-fusion-<계정>`).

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
- **디버깅 실행**(`run_kind=debug`)은 둘이 동시에 돌려도 됩니다. 메모리 32GB를 넘지 않게 합니다.
- **본 실험**(학습 시간을 재는 실행)은 인프라 담당(차가원)이 대기열로 한 번에 하나씩 돌립니다. 그동안 다른 GPU 작업은 하지 않습니다.
- 컨테이너마다 CPU 8코어·메모리 24GB 상한이 걸려 있습니다(서버 20코어·61GB). 넘으면 내 컨테이너 안의 프로세스만 종료됩니다.
- GPU 메모리는 도커로 제한할 수 없습니다. 실행 전에 `nvidia-smi`로 다른 사람의 사용량을 확인합니다.
- 다 쓰면 VS Code 창을 닫거나 `docker stop layer-fusion-$USER`로 컨테이너를 멈춥니다.
- 다른 프로젝트의 컨테이너는 건드리지 않습니다.

## 3. 실험 실행 방법 (층 벡터 추출 → 본 실험 → 재현 트랙 → 판정·그림)

GPU 서버 컨테이너(위 절차로 `verify`까지 통과한 상태)에서 아래 순서로 실행합니다. 모든 명령은 저장소 루트에서 실행합니다. 설정값(모델 버전·학습률 후보·에폭 상한·시드 등)은 `configs/week1_env.yaml`, `configs/experiment_matrix.yaml`, `configs/decision_rules.yaml`에서 읽으며, 명령줄에서 덮어쓸 수 있는 값은 디버깅 실행(`--debug` 또는 `--run-kind debug`)에만 허용됩니다. 각 명령의 전체 옵션은 `--help`로 확인합니다.

**1. 층 벡터 캐시 추출 (T-08b)** — 데이터셋·입력 설정마다 한 번, 총 5개. 이미 있는 캐시는 덮어쓰지 않습니다.
```bash
python scripts/extract_cache.py --dataset mnli --device cuda
python scripts/extract_cache.py --dataset sst2 --device cuda
python scripts/extract_cache.py --dataset imdb --input-setting L128  --device cuda
python scripts/extract_cache.py --dataset imdb --input-setting L512  --device cuda
python scripts/extract_cache.py --dataset imdb --input-setting Lfull --device cuda
```
결과: `data/cache/<dataset>[_<입력 설정>]/` (`[N, 23, 768]` float16, git 미추적).

**2. 본 실험 대기열** — 실험 행렬의 실험을 한 번에 하나씩 순차 실행합니다. 같은 명령을 다시 실행하면 이미 있는 레코드를 건너뛰고 이어서 진행하며, 첫 실패에서 멈춥니다. 결과 레코드는 `results/runs/`에 쌓입니다. 순서를 미리 보려면 `--dry-run`을 붙입니다.
```bash
python scripts/run_queue.py --experiments mnli_frozen_full mnli_frozen_small sst2_frozen_full
python scripts/run_queue.py --experiments imdb_frozen_length imdb_frozen_layer_ablation imdb_frozen_lfull_f4
# 파인튜닝: 파인튜닝할 결합 방식을 MNLI 백본 고정 결과에서 판정 규칙대로 고름 (규칙이 status: locked여야 함)
python scripts/run_queue.py --experiments mnli_finetune_full --best-fusion-from results/runs
```
본 실험은 GPU 잠금(`results/main_queue.lock`)을 잡으므로 동시에 하나만 실행됩니다(ADR 0009). `scripts/run_experiment.py`는 `run_kind=debug` 전용이라 `--run-kind main`을 거부하므로, 본 실험은 항상 위 대기열로 돌립니다. 이 스크립트는 아래 **디버깅 실행**에서 다룹니다.

**3. 논문 재현 트랙** — 본 실험과 분리된 별도 트랙입니다. 결과는 `results/reproduction/`에 저장되고 본 실험 판정·결과표에는 들어가지 않습니다.
```bash
python scripts/run_reproduction.py --datasets mnli sst2
```

**4. 판정과 결과표·그림** — 고정된 판정 규칙으로 가설을 판정하고 결과표를 만듭니다(`run_kind=debug`·재현 트랙 레코드는 제외).
```bash
python scripts/judge_and_report.py --runs-dir results/runs --rules configs/decision_rules.yaml --output-dir results/reports
python scripts/make_architecture_figure.py
python scripts/make_report_figures.py --runs-dir results/runs --output-dir docs/report/figures
python scripts/make_project_report_figures.py --runs-dir results/runs --output-dir docs/report/figures
```
그림 스크립트는 이미 있는 그림을 덮어쓰지 않으며, 다시 그리려면 `--overwrite`를 붙입니다.

**디버깅 실행** — 점검용 소규모 실행은 대기열 잠금 없이 `run_kind=debug`로 기록되며 결과표에서 제외됩니다. 학습률 후보·에폭·조기 종료·배치 크기를 명령줄에서 바꿀 수 있는 것도 이 경우뿐입니다. 대기열로 여러 건을 돌리는 예:
```bash
python scripts/run_queue.py --debug --experiments mnli_frozen_full --seeds 0 1 --fusion-methods B0 F2 --lr-candidates 1e-3 --epochs 1 --early-stopping-patience 1 --batch-size 32
```
한 건만 돌릴 때는 `scripts/run_experiment.py`를 씁니다(`--run-kind` 기본값이 `debug`).

**CPU 빠른 확인 (GPU 불필요)** — 설치(`pip install -e . --no-deps`) 직후, 표본 200건으로 추출부터 학습·기록까지 한 번 돌려 봅니다. 첫 실행은 모델·데이터 내려받기 때문에 추출에 1분 남짓(재실행은 더 빠름), 실험은 몇 초 걸립니다. 결과는 git에 올라가지 않는 `data/cache_debug/`와 `results/debug_runs/`에만 쌓입니다.
```bash
python scripts/extract_cache.py --dataset sst2 --limit 200 --dtype float16
python scripts/run_experiment.py --dataset sst2 --fusion F2 --seed 0 --cache-dir data/cache_debug/sst2_limit200 --output-dir results/debug_runs --lr-candidates 1e-3 --epochs 1 --early-stopping-patience 1 --batch-size 32
```
끝에 `eval error ... -> results/debug_runs/...json`이 한 줄 출력되면 정상입니다(표본이 작아 오차율 값 자체는 의미가 없습니다).

## 4. 데이터와 주요 하이퍼파라미터

**데이터** — 별도로 내려받을 파일이 없습니다. 첫 실행 때 Hugging Face Hub에서 자동으로 받으며(`extract_cache.py --data-dir`로 저장 위치 지정 가능), 전처리 결과는 3절의 층 벡터 캐시로 저장됩니다.

| 데이터셋 | Hub 경로 | 학습 | 평가 |
|---|---|---|---|
| MNLI | `nyu-mll/glue` (`mnli`) | `train` | `validation_matched`, `validation_mismatched` |
| SST-2 | `nyu-mll/glue` (`sst2`) | `train` | `validation` (GLUE 테스트 정답이 비공개라서) |
| IMDB | `stanfordnlp/imdb` | `train` | `test` (검증 분할이 없어서) |

- **튜닝 분할**: 학습셋에서 클래스 비율을 유지해 10%를 떼어 학습률 선택에만 씁니다. 평가셋은 선택에 쓰지 않습니다.
- **입력 길이**: MNLI·SST-2는 자르지 않습니다. IMDB는 L128(앞 32 + 뒤 94토큰), L512(앞 128 + 뒤 382토큰)로 앞뒤를 이어 붙여 길이를 맞추고, Lfull은 상한 4,096토큰 아래에서 자르지 않습니다(관측 최대 3,270).
- **층 벡터 캐시**: 문서마다 `[23, 768]`(임베딩 1 + 22개 층) float16.

**하이퍼파라미터** — 모든 결합 방식에 같은 값을 적용하며, 원본은 `configs/week1_env.yaml`입니다.

| 항목 | 값 |
|---|---|
| 학습률 후보 (백본 고정) | `{1e-4, 1e-3, 1e-2}`, 튜닝 분할에서 선택 |
| 학습률 후보 (파인튜닝) | `{2e-5, 5e-5, 8e-5}` |
| 최대 에폭 / 조기 종료 | 40 / patience 3 (튜닝 오차율·손실이 3에폭 연속 개선 없으면 최적 에폭으로 복원) |
| 배치 크기 | 32 |
| 옵티마이저 | AdamW, 가중치 감쇠 0.01 (2차원 이상 가중치에만. 편향·층 가중치·게이트는 제외) |
| 시드 | 핵심 비교 5개(0–4), 나머지·파인튜닝 3개(0–2) |

## 5. Skills 동기화

프로젝트 스킬 원본은 `.agents/skills/`에 두며, `.claude/skills/`는 `scripts/sync_skills.py`로 동기화합니다. 새 스킬은 팀 검토 후 `.agents/skills/`에 추가합니다.
```bash
python scripts/sync_skills.py --check
```
