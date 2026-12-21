# Layer Fusion Study — ModernBERT-base

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.23-FFD21E?logo=huggingface&logoColor=black)
![Datasets](https://img.shields.io/badge/HF%20Datasets-5.2-FFD21E?logo=huggingface&logoColor=black)
![pytest](https://img.shields.io/badge/pytest-9.2-0A9EDC?logo=pytest&logoColor=white)
![Dev Container](https://img.shields.io/badge/Dev%20Container-Docker-2496ED?logo=docker&logoColor=white)
![GPU](https://img.shields.io/badge/NVIDIA-RTX%205090-76B900?logo=nvidia&logoColor=white)
[![Verify](https://github.com/minyi-k03/DeepLearning-Project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/minyi-k03/DeepLearning-Project/actions/workflows/ci.yml)

**사전학습 언어모델의 여러 층을 섞으면 분류가 좋아질까?** 고정된 ModernBERT-base의 층 표현 23개(임베딩 1개 + 22개 층)를 결합하는 방식 6가지를 3개 데이터셋에서 비교한 심층학습 기말 프로젝트입니다.

**내 역할 (고용민)** 2인 팀에서 결합 방식 6종 구현 · 판정 규칙 사전 고정 · 가설 판정과 분석 · 최종 보고서를 맡았습니다. → [역할 상세](#역할)

![전체 파이프라인과 결합 방식](docs/report/figures/fig0_architecture.png)

## 요약

- 백본을 고정한 채 층마다 가중치를 학습해 섞으면, 마지막 층만 쓸 때보다 MNLI 오차율이 1.66%p 낮았습니다. 5개 시드 모두 통계적으로 유의했고 학습 때 보지 못한 장르에서도 1.62%p 차이가 유지됐습니다.
- 가중치 없이 층을 균등 평균하면 오히려 2.29%p 나빠졌습니다. 층을 섞는 것보다 어느 층에 기댈지 학습하는 것이 핵심이었습니다.
- 백본까지 파인튜닝하면 결합의 이득이 사라졌고(4.18%p → −0.12%p), 학습 데이터가 클래스당 1,000건뿐일 때는 결합이 오히려 불리했습니다.
- 파라미터 수를 맞춘 대조군(마지막 층 + MLP)이 층 가중치 결합보다 좋았습니다. 그래서 이득을 "결합 그 자체" 덕분이라고 단정하지 않았습니다.

| 자료 | 링크 |
|---|---|
| 최종 보고서 | [PDF](docs/report/project-report.pdf) · [Markdown](docs/report/project-report.md) · [Word](docs/report/project-report.docx) |
| 발표 자료 | [PDF](docs/presentation/slides.pdf) |
| 설치·실행 안내 | [docs/setup.md](docs/setup.md) |

---

## 문제와 접근

사전학습 언어모델로 분류할 때는 보통 마지막 층의 표현만 분류기에 넣습니다. 하지만 중간 층에도 쓸모 있는 정보가 있다는 연구가 많습니다. 이 프로젝트는 백본을 고정하고 23개 층 벡터를 어떻게 합치느냐에 따라 오차율이 얼마나 달라지는지, 그 효과가 데이터 양·파인튜닝 여부·입력 길이에 따라 어떻게 바뀌는지를 검증했습니다.

| 방식 | 하는 일 | 학습 파라미터 (MNLI) |
|---|---|---|
| B0 | 마지막 층만 사용 (기준선) | 2,307 |
| F1 | 23개 층 균등 평균 | 2,307 |
| F2 | 층마다 가중치 하나를 학습해 가중 평균 (ELMo 방식) | 2,330 |
| F3 | 마지막 4개 층 연결 (BERT 논문 방식) | 9,219 |
| F4 | 문서마다 층 가중치를 따로 계산하는 게이트 | 19,994 |
| B0+ | 마지막 층 + 2층 MLP. 파라미터 수를 F4에 맞춘 대조군 | 20,075 |

데이터셋은 MNLI(자연어 추론), SST-2(문장 감성), IMDB(긴 문서 감성)를 썼습니다. IMDB에서는 입력 길이를 128토큰, 512토큰, 자르지 않음의 세 가지로 비교했습니다. 본 실험은 120회, 공개 수치 재현 실험은 6회입니다.

## 핵심 결과

결과를 보기 전에 고정한 판정 규칙으로 확증 가설 6개를 판정했습니다.

| 가설 | 판정 | 근거 |
|---|---|---|
| 백본을 고정하면 결합(F2)이 마지막 층(B0)보다 낫다 | 지지 | MNLI 오차율 1.66%p 낮음, 5/5 시드 유의 |
| 처음 보는 장르에서도 유지된다 | 지지 | MNLI mismatched 1.62%p 낮음, 5/5 시드 유의 |
| 파인튜닝하면 결합 효과가 줄어든다 | 지지 | F4의 이득 4.18%p → −0.12%p, 3/3 시드 유의 |
| 데이터가 적을수록 결합 효과가 크다 | 효과 없음 (방향 반대) | 소량 데이터에서 F2가 B0보다 1.29%p 나쁨 |
| 긴 입력을 자르지 않으면 좋아진다 | 효과 없음 | 0.34%p, 2/5 시드만 유의 |
| 긴 입력의 이득이 결합에서 더 크다 | 약한 지지 | 0.39%p, 3/5 시드 유의 |

![MNLI 고정 백본, 방식별 오차율](docs/report/figures/fig1_mnli_methods.png)

과제마다 기대는 층도 달랐습니다. MNLI는 11·15·22층에, SST-2는 임베딩과 10–11층에 가중치가 몰렸습니다. 감성 분류가 추론보다 낮은 층의 정보로 풀린다는 해석과 맞습니다. 모든 F2 셀에서 시드 간 순위 상관이 0.90 이상이었습니다.

![데이터셋별 F2 층 가중치](docs/report/figures/fig4_layer_weights.png)

전체 수치표, 입력 길이 분석, ablation, 학습 곡선은 [최종 보고서](docs/report/project-report.md)에 있습니다.

## 실험 설계와 엔지니어링

- **판정 규칙 사전 고정**: "지지"의 조건(차이가 시드 표준편차 이상, 문서 단위 McNemar·부호 검정이 시드 과반에서 유의)을 결과를 보기 전에 [`configs/decision_rules.yaml`](configs/decision_rules.yaml)로 고정했습니다. 판정 코드는 이 파일이 `locked` 상태일 때만 본 실험을 판정합니다.
- **공정한 비교**: 모든 방식에 같은 학습률 후보 3개, 같은 에폭 상한, 같은 조기 종료 규칙을 적용했습니다. 하이퍼파라미터는 학습셋에서 떼어 낸 튜닝 분할로만 정했고 평가셋은 쓰지 않았습니다.
- **층 벡터 캐시**: 백본 출력(`[N, 23, 768]`, float16)을 데이터셋·입력 설정마다 한 번 추출해 두고 백본 고정 실행 114회가 모두 이 캐시를 재사용합니다.
- **CPU에서 테스트 가능한 구조**: 실행 경로와 판정 경로를 가짜 층 벡터 공급원과 합성 결과 레코드로 GPU 없이 테스트합니다. 테스트 함수 486개를 `scripts/verify.py` 하나로 실행하고 GitHub Actions가 main으로 가는 PR마다 돌립니다.
- **공용 GPU 순차 대기열**: 학습 시간을 공정하게 재려고 본 실험은 잠금 파일을 잡고 한 번에 하나씩 실행합니다. 다시 실행하면 끝난 실험을 건너뛰고 이어서 진행합니다.
- **파이프라인 검증**: ModernBERT 논문 설정으로 파인튜닝한 재현 트랙에서 MNLI matched 정확도가 공개 수치와 0.2%p 이내로 맞았습니다.
- **결정 기록**: 백본 선택, 층별 정규화, 대조군 설계 같은 주요 결정 9건을 [ADR](docs/adr/)로 남겼습니다.

## 역할

| | |
|---|---|
| 고용민 | 데이터 모듈(로더·튜닝 분할·소량 표본), 결합 방식(B0, F1–F4, B0+), 층별 정규화, 분류기, 판정 규칙 고정, 가설 판정·결과 분석·시각화, 최종 보고서, 발표 자료(PDF) |
| 차가원 | GPU 서버·실행 환경 고정, 입력 구성(앞+뒤 자르기), 층 벡터 추출·캐시, 학습·실행 모듈(학습률 선택·조기 종료), 파인튜닝 경로, 재현 트랙, 순차 실행 대기열과 실행 기록, 본 실험 120회·재현 실험 6회 실행 |

## 한계

- 결합 효과와 분류 헤드 용량을 분리하지 못했습니다. 대조군 B0+가 F2보다 좋았고 F4와 B0+의 차이는 시드 변동 수준입니다.
- 입력 길이 가설의 효과는 시드 표준편차와 비슷한 크기이고 다중 비교 보정을 하지 않았습니다.
- 백본은 ModernBERT-base 하나이고 파인튜닝은 MNLI에서만 3개 시드로 실행했습니다.

다음 단계로는 F4 게이트 뒤에 같은 MLP를 붙여 헤드 용량을 맞춘 비교, 데이터 양을 여러 단계로 나눈 실험, 다른 백본으로의 확장을 생각하고 있습니다.

## 실행 방법

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.lock && pip install -e . --no-deps
python scripts/verify.py                                # CPU 테스트, [verify] ALL PASSED 확인
```

GPU 서버 설정, 층 벡터 추출부터 판정·그림 생성까지의 전체 명령은 [docs/setup.md](docs/setup.md)에 있습니다. 실험 원본 레코드(`results/`)와 층 벡터 캐시(`data/cache/`)는 용량 때문에 git에 올리지 않았습니다.

**데이터**: 별도로 내려받을 필요 없이, 첫 실행 때 Hugging Face Hub에서 자동으로 받습니다(MNLI·SST-2는 `nyu-mll/glue`, IMDB는 `stanfordnlp/imdb`, 저장 위치는 `--data-dir`로 지정). 학습셋의 10%는 클래스 비율을 유지해 학습률 선택용 튜닝 분할로 떼어 내고 평가는 공개 검증셋(IMDB는 테스트셋)으로 합니다. IMDB 128·512토큰 설정은 문서의 앞부분과 뒷부분을 이어 붙여 길이를 맞춥니다.

**주요 하이퍼파라미터**: 학습률 후보는 백본 고정 `{1e-4, 1e-3, 1e-2}`, 파인튜닝 `{2e-5, 5e-5, 8e-5}`이고 모든 결합 방식에 같게 적용합니다. 배치 32, 최대 40에폭, 조기 종료 patience 3, AdamW(가중치 감쇠 0.01, 편향·층 가중치·게이트는 감쇠 제외)를 씁니다. 값은 [`configs/week1_env.yaml`](configs/week1_env.yaml)에 있습니다.

<details>
<summary>저장소 구조</summary>

```text
├── configs/                   # 실험 행렬, 판정 규칙, 환경 설정
├── docs/
│   ├── SPEC.md                # 요구사항·테스트 경계
│   ├── adr/                   # 설계 결정 기록
│   ├── report/                # 최종 보고서와 그림
│   ├── presentation/          # 발표 자료
│   └── setup.md               # 설치·실행 안내
├── src/layer_fusion/          # 핵심 패키지 (fusion, runner, judgment, extraction 등)
├── scripts/                   # verify.py와 실행 진입점
└── tests/                     # 단위 테스트와 seam 테스트
```

팀 작업 문서: [SPEC](docs/SPEC.md) · [용어집](GLOSSARY.md) · [작업 계획](docs/03-plan.md) · [AI 에이전트 규칙](AGENTS.md)

</details>
