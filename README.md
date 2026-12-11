# Layer Fusion Study — ModernBERT-base (Track A)

**여러 층의 표현을 섞으면 언제 분류가 좋아지는가** — 고정된 `ModernBERT-base`의 층 표현(임베딩 벡터 1개 + 22개 층 = 23개 층 벡터)을 어떻게 결합하느냐에 따라 분류 오차율이 어떻게 달라지는지 검증한 심층학습 기말 프로젝트입니다.

| | |
|---|---|
| **고용민** | 결합 방식(`B0`, `F1`~`F4`, `B0+`), 층별 정규화, 분류기, 가설 판정·분석 |
| **차가원** | 서버 환경, 층 벡터 추출·캐시, 순차 실행 대기열, 실행 기록 관리 |

### 📄 바로가기

| 자료 | 링크 |
|---|---|
| 최종 보고서 (PDF) | [docs/report/project-report.pdf](docs/report/project-report.pdf) |
| 최종 보고서 (Markdown, 그림·표 포함) | [docs/report/project-report.md](docs/report/project-report.md) |
| 최종 보고서 (Word) | [docs/report/project-report.docx](docs/report/project-report.docx) |
| 발표 자료 (PDF / PPTX) | [docs/presentation/slides.pdf](docs/presentation/slides.pdf) · [docs/presentation/층결합연구_고용민_차가원.pptx](docs/presentation/층결합연구_고용민_차가원.pptx) |
| 요구사항·테스트 경계 (단일 기준) | [docs/SPEC.md](docs/SPEC.md) |
| 설계 결정 기록 (ADR) | [docs/adr/](docs/adr/) |

> 실험 원본 결과 레코드(`results/`)와 층 벡터 캐시(`data/cache/`)는 용량 때문에 git에 올리지 않았습니다. 이 README의 표와 그림은 모두 그 레코드에서 집계한 결과이며, 그림 파일은 [docs/report/figures/](docs/report/figures/)에 있습니다.

---

## 1. 한눈에 보기

사전학습 언어모델은 보통 **마지막 층의 표현만** 분류기에 넣습니다. 이 프로젝트는 백본을 고정한 채 **여러 층을 결합하면** 오차율이 낮아지는지, 그리고 그 효과가 데이터 양·백본 학습 여부·입력 길이에 따라 어떻게 달라지는지를 **3개 데이터셋(MNLI, SST-2, IMDB), 본 실험 120회**로 검증했습니다. 판정 규칙은 결과를 보기 전(2026-11-25)에 고정했습니다.

- ✅ 백본을 고정하면 학습된 층 가중치 결합(**F2**)이 MNLI에서 마지막 층만 쓰는 기준선(**B0**)보다 오차율이 **1.66%p 낮습니다.** 5개 시드 모두 통계적으로 유의했습니다.
- ✅ 처음 보는 장르(MNLI mismatched)에서도 효과가 유지됩니다(1.62%p).
- ⚠️ 백본까지 **파인튜닝하면 결합의 이득이 사라집니다** (4.18%p → −0.12%p).
- ⚠️ 학습 데이터가 **적으면(클래스당 1,000건) 결합이 오히려 불리**했습니다.
- ➖ 긴 입력에서 결합의 추가 이득은 **작습니다** (0.39%p, 약한 지지).
- ❗ 파라미터 수를 맞춘 대조군 **B0+가 F2보다 좋았으므로**, 이득이 "결합 그 자체" 덕분이라고 단정할 수 없습니다.

---

## 2. 연구 질문과 가설

> 고정된 ModernBERT-base의 여러 층 표현을 어떻게 결합하느냐에 따라 분류 오차율이 얼마나 달라지는가? 그리고 그 효과는 데이터 양, 백본 학습 여부, 과제, 입력 길이에 따라 어떻게 달라지는가?

ModernBERT-base는 22개 층 중 8개가 **전역 어텐션**(입력 전체를 봄), 14개가 **지역 어텐션**(앞뒤 64토큰만 봄)입니다. 이 구조 때문에 "입력이 길수록 전역 층에 더 기대는가?"라는 질문(H5c)이 추가로 생깁니다.

| 가설 | 질문 | 비교 | 유형 |
|---|---|---|---|
| H1 | 백본을 고정하면 결합이 마지막 층보다 나은가? | MNLI, B0 vs F2 | 확증 |
| H4′ | 처음 보는 장르에서도 그 효과가 유지되는가? | MNLI mismatched, B0 vs F2 | 확증 |
| H3 | 백본까지 파인튜닝하면 결합 효과가 줄어드는가? | 가장 좋은 결합(F4)의 효과: 고정 vs 파인튜닝 | 확증 |
| H2 | 데이터가 적을 때 결합 효과가 더 큰가? | F2의 효과: 소량 vs 전체 | 확증 |
| H5a | 긴 입력을 자르지 않고 넣으면 좋아지는가? | IMDB, F2의 L512 vs Lfull | 확증 |
| H5b | 긴 입력의 이득이 결합에서 더 큰가? | IMDB, (L512→Lfull 이득) F2 vs B0 | 확증 |
| H4 | 과제마다 기대는 층이 다른가? | MNLI vs SST-2의 F2 층 가중치 | 탐색 |
| H5c | 입력이 길수록 전역 층에 더 기대는가? | IMDB 길이별 층 가중치, 전역/지역 층 ablation | 탐색 |

---

## 3. 모델 구조

![전체 파이프라인과 결합 방식](docs/report/figures/fig0_architecture.png)

**위쪽은 처리 흐름입니다.** 파란 괄호(백본, 층 벡터)는 한 번 추출해 캐시하고, 주황 괄호(층별 정규화, 결합, 분류기)는 실행마다 학습합니다. 백본 상자 안의 막대는 22개 층이며, 파란색이 전역 어텐션 층, 초록색이 지역 어텐션 층입니다.

입력은 고정된 ModernBERT-base를 지나 층 벡터 23개가 되고, **층별 정규화**(학습 파라미터 없는 LayerNorm)를 거친 뒤 결합 방식에 따라 벡터 z 하나로 합쳐져 선형 분류기에 들어갑니다. 정규화된 층 벡터를 ĥ₀…ĥ₂₂로 쓰며 ĥ₂₂가 마지막 층 벡터입니다.

| 방식 | 이름 | 결합식 | 의도 |
|---|---|---|---|
| **B0** | 기준선 | z = ĥ₂₂ | 마지막 층만 쓰는 일반적인 방법 |
| **F1** | 균등 평균 | z = (1/23) Σₗ ĥₗ | 가중치 학습 없이 "섞기만" 한 효과 |
| **F2** | 학습된 층 가중치 | z = Σₗ softmax(w)ₗ · ĥₗ | 층마다 가중치 하나를 데이터셋 전체에 대해 학습 (ELMo 방식) |
| **F3** | 마지막 4개 층 연결 | z = [ĥ₁₉; ĥ₂₀; ĥ₂₁; ĥ₂₂] | BERT 논문의 특징 추출 방식 |
| **F4** | 문서별 가중치 | a = softmax(W·h̄ + b), z = Σₗ aₗ · ĥₗ | 문서마다 다른 층에 기댈 수 있게 하는 게이트 |
| **B0+** | 대조군 | z = ReLU(W·ĥ₂₂ + b) | 마지막 층 + 2층 MLP. **학습 파라미터 수를 F4에 맞춘** 통제 조건 |

**학습 파라미터 수** (MNLI 3클래스 기준): B0·F1 2,307 / F2 2,330 / F3 9,219 / F4 19,994 / B0+ 20,075. 파인튜닝(백본 전체)은 약 1억 4,900만 개로, 백본 고정 조건은 그 0.01% 수준입니다.

---

## 4. 데이터셋과 실험 설정

원본 데이터는 저장소에 넣지 않으며 첫 실행 시 Hugging Face Hub(`nyu-mll/glue`의 `mnli`·`sst2`, `stanfordnlp/imdb`)에서 자동으로 내려받습니다(`--data-dir`로 경로 지정 가능).

| 데이터셋 | 과제 | 클래스 | 학습 부분(90%) | 튜닝 분할(10%) | 평가셋 | 평가 문서 수 |
|---|---|---|---|---|---|---|
| MNLI | 자연어 추론 | 3 | 353,432 | 39,270 | validation matched + mismatched | 19,647 |
| SST-2 | 문장 감성 | 2 | 60,614 | 6,735 | validation | 872 |
| IMDB | 문서 감성 | 2 | 22,500 | 2,500 | test | 25,000 |
| MNLI 소량 | 자연어 추론 | 3 | 3,000 (클래스당 1,000) | 39,270 | matched + mismatched | 19,647 |

IMDB는 입력 길이 설정을 세 가지로 비교합니다: **L128**(앞 32 + 뒤 94토큰), **L512**(앞 128 + 뒤 382토큰), **Lfull**(자르지 않음). 평가셋의 512토큰 초과 문서는 13%(3,278건)입니다.

**실험 행렬 (본 실험 120회 + 재현 트랙 6회)**

| 데이터 | 백본 | 데이터 양 | 입력 설정 | 결합 방식 | 시드 | 실행 수 | 가설 |
|---|---|---|---|---|---|---|---|
| MNLI | 고정 | 전체 | — | B0, F1, F2, F3, F4, B0+ | 5 | 30 | H1, H4′ |
| MNLI | 고정 | 소량 | — | B0, F1, F2 | 3 | 9 | H2 |
| MNLI | 파인튜닝 | 전체 | — | B0, F4 | 3 | 6 | H3 |
| SST-2 | 고정 | 전체 | — | B0, F1, F2 | 3 | 9 | H4 |
| IMDB | 고정 | 전체 | L128, L512, Lfull | B0, F1, F2 | 5 | 45 | H5a, H5b |
| IMDB | 고정 | 전체 | L128, L512, Lfull | F2 전역 층만 / 지역 층만 | 3 | 18 | H5c |
| IMDB | 고정 | 전체 | Lfull | F4 | 3 | 3 | H5c |
| MNLI, SST-2 | 재현 트랙 | 전체 | — | 논문 분류 헤드 | 3 | 6 (별도) | 공개 수치 재현 |

**공정한 비교를 위한 원칙**
- **같은 재료**: 백본을 고정한 114회는 같은 층 벡터 캐시를 쓰고, 파인튜닝 6회는 캐시 없이 같은 학습 분할로 돌립니다.
- **같은 튜닝 예산**: 학습률 후보 3개(백본 고정 `{1e-4, 1e-3, 1e-2}`, 파인튜닝 `{2e-5, 5e-5, 8e-5}`), 같은 에폭 상한(40), 같은 조기 종료 규칙(3에폭), 배치 크기 32, AdamW(감쇠 0.01, 편향·층 가중치·게이트는 0).
- **평가셋 미사용**: 학습률·조기 종료는 학습셋에서 뗀 튜닝 분할로만 정합니다.
- **반복 실험**: 핵심 비교는 5개 시드, 나머지는 3개 시드.
- **사전 고정**: 판정 규칙을 결과를 보기 전에 [`configs/decision_rules.yaml`](configs/decision_rules.yaml)로 고정했습니다. "지지"는 (1) 차이가 시드 간 표준편차 이상이고 (2) 문서 단위 검정(McNemar·부호 검정)이 시드 과반에서 유의하며 방향이 같을 때만 판정합니다.

실행 환경: RTX 5090 (32GB) 1장, Python 3.11, PyTorch 2.15.0, transformers 5.23.0. 학습 시간을 공정하게 재려고 본 실험은 한 번에 하나씩 순차 실행했습니다.

---

## 5. 실험 결과

### 5.1 확증 가설 판정 요약

| 가설 | 판정 | 핵심 수치 |
|---|---|---|
| H1 고정 백본에서 결합이 낫다 | ✅ **지지** | MNLI F2가 B0보다 오차율 1.66%p 낮음, 5/5 시드 유의 |
| H4′ 처음 보는 장르에서도 유지된다 | ✅ **지지** | mismatched에서 1.62%p 낮음, 5/5 시드 유의 |
| H3 파인튜닝하면 효과가 줄어든다 | ✅ **지지** | F4의 이득 4.18%p(고정) → −0.12%p(파인튜닝), 3/3 시드 유의 |
| H2 소량 데이터에서 효과가 더 크다 | ❌ **효과 없음** (방향 반대) | 소량에서 F2가 B0보다 1.29%p 나쁨 |
| H5a 긴 입력이 효과가 있다 | ❌ **효과 없음** | F2의 L512→Lfull 이득 0.34%p, 2/5 시드만 유의 |
| H5b 긴 입력의 이득이 결합에서 더 크다 | ✅ **지지 (약함)** | 이득 차이 0.39%p, 3/5 시드 유의 |

탐색 가설 H4·H5c는 판정 없이 5.5절에서 경향만 보고합니다.

### 5.2 MNLI: 고정 백본에서의 결합 효과 (H1, H4′)

오차율 %, 평균 ± 시드 표준편차 (낮을수록 좋음). 평가셋 19,647문서.

| 조건 | 방식 | 전체 | matched | mismatched | 학습 파라미터 | 시드 |
|---|---|---|---|---|---|---|
| 고정·전체 | B0 | 43.27 ± 0.20 | 43.81 ± 0.35 | 42.74 ± 0.17 | 2,307 | 5 |
| | F1 | 45.56 ± 0.22 | 46.08 ± 0.21 | 45.04 ± 0.33 | 2,307 | 5 |
| | **F2** | **41.62 ± 0.28** | **42.11 ± 0.20** | **41.12 ± 0.39** | 2,330 | 5 |
| | F3 | 41.65 ± 0.18 | 42.33 ± 0.37 | 40.97 ± 0.23 | 9,219 | 5 |
| | F4 | 39.05 ± 0.17 | 39.72 ± 0.13 | 38.37 ± 0.26 | 19,994 | 5 |
| | B0+ (대조군) | 39.57 ± 0.35 | 40.18 ± 0.54 | 38.96 ± 0.24 | 20,075 | 5 |
| 고정·소량 | B0 | 50.60 ± 0.55 | 51.01 ± 0.51 | 50.20 ± 0.77 | 2,307 | 3 |
| | F1 | 52.49 ± 0.59 | 52.76 ± 0.28 | 52.23 ± 0.90 | 2,307 | 3 |
| | F2 | 51.89 ± 0.55 | 52.71 ± 0.72 | 51.08 ± 0.73 | 2,330 | 3 |
| 파인튜닝·전체 | B0 | 11.78 ± 0.08 | 12.00 ± 0.10 | 11.56 ± 0.19 | 149,016,579 | 3 |
| | F4 | 11.90 ± 0.35 | 11.98 ± 0.33 | 11.82 ± 0.42 | 149,034,266 | 3 |

![MNLI 고정 백본, 방식별 오차율](docs/report/figures/fig1_mnli_methods.png)

- F2는 B0보다 **1.66%p 낮고**, mismatched에서도 1.62%p 낮습니다(H1·H4′ 지지).
- **층을 균등 평균한 F1은 B0보다 2.29%p 나쁩니다.** 층을 섞는 것만으로는 도움이 되지 않고, 어느 층에 기댈지를 **학습**해야 이득이 납니다.
- 가장 낮은 방식은 F4(39.05%), 바로 뒤가 대조군 B0+(39.57%)입니다. F4 − B0+ 차이(0.52%p)는 시드 변동과 비슷한 크기입니다.

**학습 곡선** — (a) 백본 고정 MNLI, (b) 파인튜닝 MNLI. 고정 조건에서는 F4가 가장 먼저 낮은 오차에 도달하고, 파인튜닝은 1–2에폭에서 가장 낮고 그 뒤 과적합이 시작됩니다.

![튜닝 분할 오차율의 학습 곡선](docs/report/figures/fig5_learning_curves.png)

### 5.3 파인튜닝과 데이터 양 (H3, H2)

B0 대비 오차율 감소(%p, 양수면 결합이 더 좋음, 공통 시드 0–2). 왼쪽이 H3(F4, 고정 vs 파인튜닝), 오른쪽이 H2(F2, 전체 vs 소량)입니다.

![조건에 따른 결합 효과](docs/report/figures/fig2_effects.png)

- **H3 지지**: F4의 이득이 고정 백본에서 4.18%p였지만 파인튜닝에서는 −0.12%p로 사라졌습니다. 파인튜닝만으로 오차율이 43%대에서 11%대로 떨어지므로 층 결합은 파인튜닝을 **대신할 수는 없지만**, 학습 파라미터가 약 2만 개이고 수 분이면 끝나는 저비용 대안입니다.
- **H2 효과 없음(방향 반대)**: F2의 효과가 전체 데이터에서 +1.46%p, 소량 데이터에서 **−1.29%p**였습니다.

아래 그림이 H2의 정성적 단서입니다. 전체 데이터(위)에서는 11·15·22층에 가중치가 몰리지만, 소량 데이터(아래)에서는 모든 층에 고르게 퍼져 F1처럼 작동합니다. MNLI에서 F1은 B0보다 나쁘므로 소량 F2도 나빠졌다고 해석할 수 있습니다(별도 검증은 하지 않은 해석).

![MNLI F2 층 가중치, 전체 vs 소량](docs/report/figures/fig7_mnli_small_weights.png)

### 5.4 IMDB: 입력 길이 (H5a, H5b)

오차율 %, 평균 ± 시드 표준편차.

| 데이터·방식 | L128 | L512 | Lfull | 학습 파라미터 | 시드 |
|---|---|---|---|---|---|
| IMDB B0 | 16.63 ± 0.45 | 14.00 ± 0.15 | 14.05 ± 0.36 | 1,538 | 5 |
| IMDB F1 | 16.05 ± 0.10 | 13.41 ± 0.31 | 13.23 ± 0.30 | 1,538 | 5 |
| IMDB F2 | 15.88 ± 0.69 | 13.21 ± 0.37 | **12.88 ± 0.06** | 1,561 | 5 |
| IMDB F2 전역 층만 | 15.85 ± 0.42 | 13.29 ± 0.24 | 13.20 ± 0.12 | 1,546 | 3 |
| IMDB F2 지역 층만 | 16.45 ± 0.63 | 13.78 ± 0.21 | 13.92 ± 0.35 | 1,552 | 3 |
| IMDB F4 | — | — | 12.42 ± 0.37 | 19,225 | 3 |
| SST-2 B0 / F1 / F2 | 18.39 ± 0.29 / 17.89 ± 0.46 / 17.13 ± 0.46 (입력 길이 설정 없음) | | | 1,538 / 1,538 / 1,561 | 3 |

![IMDB 입력 길이와 길이 구간별 이득](docs/report/figures/fig3_imdb_length.png)

(a) 입력 설정별 오차율, (b) L512 → Lfull로 바꿨을 때 길이 구간별 오차율 감소(%p).

- L128 → L512에서는 세 방식 모두 오차율이 약 2.6%p 낮아집니다. 입력을 더 많이 본 효과이며 결합과는 관계가 없습니다.
- L512 → Lfull의 이득은 **512토큰을 넘는 문서에 몰려 있습니다.** F2는 512–1,024 구간에서 1.4%p, 1,024 초과 구간에서 2.1%p 좋아졌지만 512 이하 구간은 0.2%p로 변화가 거의 없습니다. 긴 문서가 전체의 13%뿐이라 전체 평균에서는 희석됩니다.
- **H5a 효과 없음 / H5b 약한 지지.** H5b의 0.39%p 중 절반 이상(0.23%p)은 층을 "섞는" 것만으로(F1 − B0) 나옵니다.

### 5.5 Ablation Study 종합

값은 "앞 방식 − 뒤 방식"의 오차율 차이(%p)이며 **음수면 앞 방식이 더 좋습니다.**

| 무엇을 빼거나 바꿨나 | 비교 | MNLI (고정·전체) | SST-2 | IMDB Lfull | 읽는 법 |
|---|---|---|---|---|---|
| ① 층 섞기 (가중치 학습 없음) | F1 − B0 | +2.29 | −0.50 | −0.82 | MNLI에서는 나빴고 SST-2·IMDB에서는 좋았다 |
| ② 층 가중치 학습 | F2 − F1 | −3.94 | −0.76 | −0.35 | **세 데이터셋 모두** 평균 오차율이 낮았다 |
| ③ ①+② 전체 | F2 − B0 | −1.66 | −1.26 | −1.17 | 결합 전체의 효과 (MNLI는 H1) |
| ④ 문서별 가중치 | F4 − F2 | −2.57 | — | −0.46 | 파라미터가 약 8.6배 많음(⑥ 참고) |
| ⑤ 층 연결 방식 | F3 − B0 | −1.62 | — | — | 마지막 4개 층 연결도 F2와 비슷 |
| ⑥ 파라미터 수 통제 | F4 − B0+ | −0.52 | — | — | 같은 파라미터 수에서 근소 차이 (시드 변동 수준) |
| | B0+ − F2 | −2.05 | — | — | 큰 MLP 헤드가 F2보다 낮았다 |
| ⑦ 전역 층만 사용 | F2 전역만 − F2 전체 | — | — | +0.32 | 전체 층과 비슷한 수준 |
| ⑧ 지역 층만 사용 | F2 지역만 − F2 전체 | — | — | +1.04 | 전체 층보다 높았다 |
| ⑨ 학습 데이터 축소 | F2 − B0, 소량 | +1.29 | — | — | 데이터가 적으면 결합이 불리 (H2) |
| ⑩ 백본 파인튜닝 | F4 − B0, 파인튜닝 | +0.12 | — | — | 파인튜닝하면 결합 이득이 사라짐 (H3) |

①–⑧은 해당 셀의 모든 시드 평균 차이이고, ⑨·⑩은 공통 시드 0–2 기준입니다. ③의 MNLI·⑨·⑩만 사전 판정 규칙의 대상이며 나머지는 검정하지 않은 경향입니다.

**읽을 점**: (1) 세 데이터셋 모두에서 일관되게 오차율을 낮춘 요소는 **가중치 학습**(②)이었습니다. (2) F4가 F2보다 좋은 데에는 헤드 크기 차이가 섞여 있습니다. (3) 층 결합 없이 마지막 층에 큰 MLP를 붙인 **B0+가 F2보다 2.05%p 낮아**, "결합 덕분"이라고 단정할 수 없고 분류 헤드의 **용량**이 결합만큼 중요할 수 있습니다.

전역 층만 / 지역 층만 쓴 F2가 학습한 층 가중치입니다(IMDB, 3시드, 위 L512 · 아래 Lfull).

![전역 층만 / 지역 층만 쓴 F2의 층 가중치](docs/report/figures/fig6_ablation_weights.png)

### 5.6 정성 분석: 모델은 어느 층에 기대는가 (H4, H5c, 탐색)

![데이터셋별 F2 층 가중치](docs/report/figures/fig4_layer_weights.png)

위: MNLI(5시드), 가운데: SST-2(3시드), 아래: IMDB Lfull(5시드). emb는 임베딩 벡터입니다. 모든 F2 셀에서 시드 간 순위 상관이 0.90 이상이어서 우연한 한 번의 결과가 아닙니다.

- **H4 — 과제마다 기대는 층이 다릅니다.** MNLI(추론)는 11·15·22층에 집중(무게중심 14.8층), SST-2(감성)는 임베딩과 10–11층에 집중(무게중심 10.0층)합니다. 추론보다 감성 분류가 더 낮은 층의 정보로 풀린다는 해석과 일관됩니다.
- **H5c — 입력이 길수록 전역 층에 더 기댑니다.** IMDB F2의 전역 층 가중치 비율이 **L128 40% → L512 63% → Lfull 64%**로 늘었고, F4에서는 문서 길이와 전역 층 비율의 순위 상관이 **0.85**였습니다. 다만 IMDB 가중치는 임베딩·1층·22층에 집중되어 있어 "전역 층 전반"이 아니라 이 두 층의 효과일 수 있고, 상관이 곧 인과는 아닙니다.

### 5.7 재현 트랙: 공개 수치와의 비교

파이프라인이 정상인지 확인하려고, ModernBERT 논문의 분류 헤드와 학습 설정으로 백본 전체를 파인튜닝해 공개 수치와 비교했습니다. 조건이 달라 본 실험 표와 판정에는 넣지 않았습니다.

| 데이터 | 시드별 오차율 | 평균 ± 표준편차 (정확도) | 공개 수치 (정확도) | 차이 |
|---|---|---|---|---|
| MNLI matched | 11.07 / 11.21 / 10.93 | 11.07 ± 0.14 (88.93) | 10.9 (89.1) | +0.17%p |
| MNLI mismatched | 10.86 / 10.77 / 10.94 | 10.86 ± 0.09 | — | — |
| SST-2 | 5.39 / 5.16 / 4.47 | 5.01 ± 0.48 (94.99) | 4.0 (96.0) | +1.01%p |

MNLI는 공개 수치와 0.2%p 이내로 재현되었습니다. SST-2는 평가셋이 872문서라 1%p가 약 9문서이고, 논문은 하이퍼파라미터를 탐색해 최고 점수를 보고한 반면 우리는 고정 설정으로 3회 평균을 냈으므로 같은 조건의 비교는 아닙니다.

---

## 6. 한계점과 향후 과제

**한계점**
- **결합 효과와 헤드 용량을 분리하지 못했습니다.** B0+가 F2·F3보다 좋았고 F4와 B0+의 차이는 시드 변동 수준입니다. B0+는 MNLI에서만 실행했습니다.
- **효과 크기가 작은 가설이 있습니다.** H5a·H5b의 효과는 시드 표준편차와 비슷하고, 다중 비교 보정을 하지 않았습니다.
- **층 가중치는 독립 기여가 아닙니다.** 지역 층은 앞선 전역 층의 출력을 입력으로 받으므로 "어느 층의 출력에 기대는 경향"으로만 해석했습니다.
- **범위가 좁습니다.** 백본은 ModernBERT-base 하나이고, 파인튜닝은 MNLI의 B0·F4 3시드뿐이며, SST-2 평가셋(872문서)은 검정력이 낮습니다.

**향후 과제**
- F4 게이트 뒤에 B0+와 같은 MLP를 붙인 "F4+MLP"로 같은 헤드 용량에서 결합 여부만 다르게 비교
- 효과가 작은 비교의 시드 수 확대와 다중 비교 보정(Holm 등)
- 데이터 양을 여러 단계(1천 / 1만 / 10만 건)로 늘려 효과가 바뀌는 지점 탐색
- ModernBERT-large, BERT-base로 확장하고 IMDB 파인튜닝 조건 추가

전체 한계와 해석상의 주의점은 [보고서 6장](docs/report/project-report.md)을 참고하세요.

---

## 7. 저장소 구조

```text
├── GLOSSARY.md                # 용어 단일 기준
├── AGENTS.md / CLAUDE.md      # AI 에이전트 공통 규칙
├── configs/                   # 실험 행렬, 판정 규칙(11/30 고정), 1주차 환경 설정
├── docs/
│   ├── SPEC.md                # 요구사항 단일 기준
│   ├── adr/                   # 설계 결정 기록
│   ├── 03-plan.md             # WBS 계획·Task별 진행 현황
│   ├── report/                # 최종 보고서(PDF/MD/DOCX)와 figures/ (그림 PNG)
│   └── presentation/          # 발표 자료
├── src/layer_fusion/          # 핵심 패키지 (contracts, layers, data, inputs, extraction, providers, fusion, runner, judgment, reporting)
├── scripts/                   # verify.py, sync_skills.py, CLI 진입점
├── tests/                     # 단위 테스트 및 Seam ①②③ 테스트
├── data/cache/                # 추출된 층 벡터 캐시 (git 미추적)
└── results/                   # 실행 레코드, 보고서 산출물, 재현 트랙 결과 (git 미추적)
```

---

## 8. 재현 방법

<details>
<summary><b>설치 및 검증 (로컬 CPU)</b></summary>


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

</details>

<details>
<summary><b>GPU 서버 (공용, 개발 컨테이너)</b></summary>

연구실 서버 `metis`(RTX 5090 1장, 32GB)는 두 사람이 나눠 씁니다. 각자 자기 서버 계정으로 접속해 **자기 폴더·자기 컨테이너**를 씁니다. 설정은 `.devcontainer/devcontainer.json` 하나를 같이 쓰고, 컨테이너 이름은 서버 계정 이름으로 자동으로 붙습니다(`layer-fusion-<계정>`).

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

</details>

<details>
<summary><b>실험 실행 방법 (층 벡터 추출 → 본 실험 → 재현 트랙 → 판정·그림)</b></summary>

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
본 실험은 GPU 잠금(`results/main_queue.lock`)을 잡으므로 동시에 하나만 실행됩니다(ADR 0009).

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

**디버깅 실행 (`run_kind=debug`)** — 점검용 소규모 실행은 대기열 잠금 없이 `debug`로 기록되며 결과표에서 제외됩니다. GPU 없이 CPU에서도 작은 표본 캐시로 1분 안에 동작을 확인할 수 있습니다(모델·데이터 첫 다운로드 시간 제외).
```bash
python scripts/extract_cache.py --dataset sst2 --limit 200 --dtype float16
python scripts/run_experiment.py --dataset sst2 --fusion F2 --seed 0 \
    --cache-dir data/cache_debug/sst2_limit200 --output-dir results/debug_runs \
    --lr-candidates 1e-3 --epochs 1 --early-stopping-patience 1 --batch-size 32
python scripts/run_queue.py --debug --experiments mnli_frozen_full --seeds 0 1 \
    --fusion-methods B0 F2 --lr-candidates 1e-3 --epochs 1 --early-stopping-patience 1 --batch-size 32
```

</details>

---

## 9. 문서와 팀 규칙

- 요구사항 및 테스트 경계: [`docs/SPEC.md`](docs/SPEC.md)
- 공용 용어집: [`GLOSSARY.md`](GLOSSARY.md)
- 설계 결정(ADR): [`docs/adr/`](docs/adr/)
- 작업 분해 및 Task별 진행 상황: [`docs/03-plan.md`](docs/03-plan.md)
- AI 에이전트 공통 규칙: [`AGENTS.md`](AGENTS.md)

**Skills 동기화** — 프로젝트 스킬 원본은 `.agents/skills/`에 두며, `.claude/skills/`는 `scripts/sync_skills.py`로 동기화합니다.
```bash
python scripts/sync_skills.py --check
```
