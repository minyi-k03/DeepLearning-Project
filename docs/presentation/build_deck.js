// T-09c 최종 발표 자료 생성 스크립트.
// 모든 수치는 docs/report/final-report.md(T-09b 확정본)에서 옮겼다. 수치를 바꿀 때는 보고서를 먼저 고친다.
//
// 실행 (pptxgenjs는 저장소 밖에 설치):
//   NODE_PATH=<node_modules>:<node_modules>/pptxgenjs/node_modules node docs/presentation/build_deck.js
//   (jszip은 pptxgenjs 안에 함께 설치되므로 두 경로를 모두 준다)
//   PPTX_SKILL_DIR=<pptx 스킬 경로>를 주면 테마 색을 deck에 기록한다(apply_theme.js).
// 출력: docs/presentation/층결합연구_고용민_차가원.pptx (이미 있으면 --overwrite 없이는 덮어쓰지 않는다)
//
// PDF: Microsoft PowerPoint(macOS는 맑은 고딕 포함)로 PPTX를 열어 PDF로 저장한다.
//   macOS LibreOffice는 이 환경에서 한글 글꼴을 읽지 못해 한글이 빠진 PDF를 만든다(2026-12-03 확인).
//
// 구성 (발표 8분 + 질의응답 5–7분, 12/14 공지): 본 발표 9장 → 부록 구분 장 → 부록 5장(질의응답용).
// 슬라이드마다 함수 하나이고, 순서는 맨 아래 MAIN_SLIDES·APPENDIX_SLIDES가 정한다. 발표자는 미정이라 노트는 중립 말투로 쓴다.

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const FIG = path.join(HERE, "..", "report", "figures");
// PDF 변환용: 맑은 고딕이 없는 기기(macOS LibreOffice 등)에서는 DECK_FONT로 설치된 한글 글꼴을 지정하고
// DECK_OUT으로 다른 파일에 출력한 뒤 그 파일을 PDF로 변환한다. 제출용 PPTX는 기본값(맑은 고딕)으로 만든다.
const FONT = process.env.DECK_FONT || "Malgun Gothic";
const OUT = process.env.DECK_OUT ? path.resolve(process.env.DECK_OUT) : path.join(HERE, "층결합연구_고용민_차가원.pptx");

if (fs.existsSync(OUT) && !process.argv.includes("--overwrite")) {
  console.error(`${OUT} already exists; pass --overwrite to rebuild`);
  process.exit(1);
}

const THEME = {
  name: "Layer Fusion",
  headFontFace: FONT,
  bodyFontFace: FONT,
  colors: {
    dk1: "1B2430", // 본문
    lt1: "FFFFFF",
    dk2: "0E3B43", // 어두운 배경(표지·결론)
    lt2: "EEF3F2", // 카드 바탕
    accent1: "0F766E", // 지지
    accent2: "C2410C", // 약한 지지·주의
    accent3: "9F1239", // 효과 없음
    accent4: "5B6B7A", // 보조 글씨
    accent5: "CFE3E0", // 지역 층·옅은 강조
    accent6: "134E4A",
    hlink: "0F766E",
    folHlink: "134E4A",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333" x 7.5"
pres.title = "ModernBERT-base 층 결합은 언제 효과가 있는가";
pres.author = "고용민, 차가원";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

const W = 13.333;
const M = 0.6; // 좌우 여백
const CW = W - 2 * M; // 본문 폭

// ---------- 레이아웃 ----------
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text2 },
  objects: [
    {
      placeholder: {
        options: { fontFace: FONT, name: "title", type: "title", x: M, y: 2.0, w: CW, h: 1.6, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "bottom", margin: 0 },
        text: "",
      },
    },
    {
      placeholder: {
        options: { fontFace: FONT, name: "body", type: "body", x: M, y: 3.8, w: CW, h: 2.6, fontSize: 18, color: C.accent5, valign: "top", margin: 0 },
        text: "",
      },
    },
  ],
});

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, M, 0.6, M],
  objects: [
    {
      placeholder: {
        options: { fontFace: FONT, name: "title", type: "title", x: M, y: 0.35, w: CW, h: 0.85, fontSize: 28, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 },
        text: "",
      },
    },
    { text: { text: "ModernBERT-base 층 결합 · 심층학습 기말 프로젝트 Track A", options: { fontFace: FONT, x: M, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
  ],
  slideNumber: { fontFace: FONT, x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});

// ---------- 공통 요소 ----------
const VERDICT = {
  support: { label: "지지", fill: C.accent1 },
  weak: { label: "지지 · 약함", fill: C.accent2 },
  none: { label: "효과 없음", fill: C.accent3 },
  explore: { label: "탐색적 · 판정 없음", fill: C.accent4 },
};

function pill(slide, x, y, w, kind, name) {
  const v = VERDICT[kind];
  slide.addText(v.label, {
    shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.5,
    x, y, w, h: 0.36, fill: { color: v.fill }, color: C.background1,
    fontSize: 12, bold: true, align: "center", valign: "middle", margin: 0,
    objectName: name || `pill-${kind}`,
  });
}

function card(slide, x, y, w, h, name, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 }, line: { type: "none" }, objectName: name,
  });
}

function text(slide, t, opts) {
  slide.addText(t, Object.assign({ isTextBox: true, margin: 0, color: C.text1, fontSize: 14, valign: "top" }, opts));
}

function figure(slide, file, x, y, w, alt) {
  const p = path.join(FIG, file);
  const { width, height } = pngSize(p);
  slide.addImage({ path: p, x, y, w, h: (w * height) / width, altText: alt, objectName: file });
  return (w * height) / width;
}

function pngSize(p) {
  const b = fs.readFileSync(p);
  return { width: b.readUInt32BE(16), height: b.readUInt32BE(20) };
}

function stat(slide, x, y, w, big, label, color, bigSize) {
  text(slide, big, { x, y, w, h: 0.85, fontSize: bigSize || 44, bold: true, color: color || C.accent1, valign: "bottom" });
  text(slide, label, { x, y: y + 0.92, w, h: 0.9, fontSize: 14, color: C.text1 });
}

// 모든 글자에 글꼴을 직접 적는다(<a:latin>·<a:ea>). 테마 글꼴만 두면 LibreOffice 등은 테마를 무시하고
// 대체 글꼴로 그려 한글이 빠진다.
function addSlide(masterName) {
  const s = pres.addSlide({ masterName });
  const addText = s.addText.bind(s);
  const addTable = s.addTable.bind(s);
  s.addText = (t, o) => addText(t, Object.assign({ fontFace: FONT }, o));
  s.addTable = (rows, o) => addTable(rows, Object.assign({ fontFace: FONT }, o));
  return s;
}

let inAppendix = false; // 부록 슬라이드에는 오른쪽 위에 "부록 · 질의응답" 표시를 단다

function content(title, notes) {
  const s = addSlide("CONTENT");
  s.addText(title, { placeholder: "title" });
  if (inAppendix) {
    s.addText("부록 · 질의응답", {
      x: W - M - 1.7, y: 0.08, w: 1.7, h: 0.28, fontSize: 11, bold: true, color: C.accent4, align: "right", margin: 0, objectName: "appendix-tag",
    });
  }
  s.addNotes(notes);
  return s;
}

const APPENDIX_NOTE = "[부록 · 질의응답용, 본 발표에서는 넘기지 않음]\n";

// ---------- 1. 표지 ----------
function slideCover() {
  const s = addSlide("DARK");
  s.addText("ModernBERT-base 층 결합은\n언제 효과가 있는가", { placeholder: "title" });
  s.addText(
    [
      { text: "고정 백본의 여러 층 벡터를 결합한 분류 오차율 연구", options: { breakLine: true } },
      { text: " ", options: { breakLine: true, fontSize: 10 } },
      { text: "심층학습 기말 프로젝트 · Track A 고차원 구조 설계", options: { breakLine: true, fontSize: 16 } },
      { text: "고용민 (모델 · 결합 · 판정)   차가원 (인프라 · 추출 · 실행)   2026. 12. 14", options: { fontSize: 16 } },
    ],
    { placeholder: "body" }
  );
  s.addNotes(
    "[본 발표 1/9 · 약 15초]\n" +
      "안녕하세요. 저희 팀은 Track A를 골라, 사전학습된 ModernBERT-base의 여러 층 표현을 어떻게 결합하느냐에 따라 분류 오차율이 달라지는지를 실험했습니다. " +
      "모델·결합·판정은 고용민, 인프라·층 벡터 추출·GPU 실행은 차가원이 맡았습니다."
  );
}

// ---------- 2. 질문과 판정 요약 ----------
function slideSummary() {
  const s = content(
    "질문 하나에 판정 여섯 개: 결합은 고정 백본에서만 이득이다",
    "[본 발표 2/9 · 약 1분]\n" +
      "질문은 하나입니다. 백본을 고정한 채 여러 층 벡터를 결합하면, 마지막 층만 쓰는 것보다 오차율이 낮아지는가. 그리고 그 효과가 언제 커지고 언제 사라지는가입니다.\n" +
      "결론부터 보여 드리면, 확증 가설 여섯 개 중 넷이 지지, 둘이 효과 없음입니다. 고정 백본에서는 결합이 낫고(H1), 처음 보는 장르에서도 유지되며(H4′), 파인튜닝하면 이득이 사라집니다(H3). " +
      "반대로 소량 데이터에서 더 유리할 거라는 H2는 오히려 반대로 나왔고, 긴 입력 효과는 작습니다. 이 판정은 모두 결과를 보기 전에 고정한 규칙으로 냈습니다."
  );
  const top = 1.5;
  card(s, M, top, 4.1, 5.25, "question-card", C.text2);
  text(s, "연구 질문", { x: M + 0.35, y: top + 0.35, w: 3.4, h: 0.4, fontSize: 14, bold: true, color: C.accent5 });
  text(s, "고정된 ModernBERT-base의 여러 층 벡터를 결합하면, 마지막 층만 쓸 때보다 분류 오차율이 낮아지는가?", {
    x: M + 0.35, y: top + 0.85, w: 3.4, h: 2.2, fontSize: 20, bold: true, color: C.background1,
  });
  text(s, "그 효과는 데이터 양, 파인튜닝, 장르, 입력 길이에 따라 어떻게 달라지는가?", {
    x: M + 0.35, y: top + 3.1, w: 3.4, h: 1.0, fontSize: 15, color: C.accent5,
  });
  text(s, "확증 가설 6개 · 탐색 가설 2개\n판정 규칙 고정: 2026-11-25", {
    x: M + 0.35, y: top + 4.25, w: 3.4, h: 0.7, fontSize: 12, color: C.accent5,
  });

  const rows = [
    ["H1", "고정 백본에서 결합이 더 낫나", "support", "−1.66%p\n5/5 시드 유의"],
    ["H4′", "처음 보는 장르에서도 유지되나", "support", "−1.62%p\n5/5 시드 유의"],
    ["H3", "파인튜닝하면 효과가 줄어드나", "support", "4.18 → −0.12%p\n3/3 시드 유의"],
    ["H2", "소량 데이터에서 효과가 더 큰가", "none", "−1.29%p\n예상과 반대 방향"],
    ["H5b", "긴 입력의 이득이 결합에서 더 큰가", "weak", "+0.39%p\n3/5 시드 유의"],
    ["H5a", "긴 입력 자체가 효과 있나", "none", "+0.34%p\n2/5 시드 유의"],
  ];
  const rx = M + 4.4, rw = CW - 4.4, rh = 0.75, gap = 0.15;
  rows.forEach(([h, q, kind, num], i) => {
    const y = top + i * (rh + gap);
    card(s, rx, y, rw, rh, `row-${h}`);
    text(s, h, { x: rx + 0.25, y, w: 0.7, h: rh, fontSize: 18, bold: true, color: C.text2, valign: "middle" });
    text(s, q, { x: rx + 1.05, y, w: 2.85, h: rh, fontSize: 15, valign: "middle" });
    pill(s, rx + 3.95, y + (rh - 0.36) / 2, 1.35, kind, `pill-${h}`);
    const [val, sub] = num.split("\n");
    text(s, [
      { text: val, options: { bold: true, fontSize: 16, breakLine: true } },
      { text: sub, options: { fontSize: 11, color: C.accent4 } },
    ], { x: rx + 5.45, y, w: rw - 5.55, h: rh, valign: "middle" });
  });
}

// ---------- 3. 결합 방식 ----------
function slideMethods() {
  const s = content(
    "백본은 고정하고, 층 벡터를 섞는 방식만 바꾼다",
    "[본 발표 3/9 · 약 1분]\n" +
      "ModernBERT-base는 22층이고, 1·4·7…22층의 8개 층은 문서 전체를 보는 전역 어텐션, 나머지 14개는 앞뒤 64토큰만 보는 지역 어텐션입니다. " +
      "임베딩을 포함한 23개 층에서 토큰 평균으로 층 벡터를 만들고, 한 번 추출해 캐시합니다. 모든 결합 방식과 시드가 같은 캐시를 씁니다.\n" +
      "바꾸는 것은 오른쪽의 결합 방식뿐입니다. B0는 마지막 층만, F1은 균등 평균, F2는 층마다 가중치 하나를 학습하는 대표 방식, F3는 마지막 4층 이어붙이기, F4는 문서마다 층 가중치가 달라지는 게이트입니다. " +
      "B0+는 마지막 층만 쓰되 파라미터 수를 F4에 맞춘 대조군으로, 'F4가 좋은 게 단지 파라미터가 많아서인가'를 확인하려고 넣었습니다."
  );
  // 층 스택
  const sx = M, sw = 2.5, bh = 0.42, step = 0.52, sy = 1.65;
  const layers = [
    ["22층 · 전역", true], ["21층 · 지역", false], ["⋮", null], ["2층 · 지역", false], ["1층 · 전역", true], ["임베딩", false],
  ];
  layers.forEach(([lab, global], i) => {
    const y = sy + i * step;
    if (global === null) {
      text(s, lab, { x: sx, y, w: sw, h: bh, fontSize: 16, align: "center", valign: "middle", color: C.accent4 });
      return;
    }
    s.addText(lab, {
      shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.1, x: sx, y, w: sw, h: bh,
      fill: { color: global ? C.accent1 : C.accent5 }, color: global ? C.background1 : C.text1,
      fontSize: 13, bold: true, align: "center", valign: "middle", margin: 0, objectName: `layer-${i}`,
    });
  });
  text(s, "고정된 ModernBERT-base\n층 벡터 23개 (토큰 평균)", { x: sx, y: sy + 6 * step + 0.05, w: sw, h: 0.65, fontSize: 12, color: C.accent4, align: "center" });

  const fx = sx + sw + 0.55, fw = 1.95;
  s.addShape(pres.shapes.LINE, { x: sx + sw + 0.1, y: sy + 2.5 * step + bh / 2, w: 0.4, h: 0, line: { color: C.accent4, width: 2, endArrowType: "triangle" }, objectName: "arrow-1" });
  s.addText("결합 방식", {
    shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.1, x: fx, y: sy + 1.95, w: fw, h: 0.75,
    fill: { color: C.text2 }, color: C.background1, fontSize: 16, bold: true, align: "center", valign: "middle", margin: 0, objectName: "fusion-box",
  });
  s.addShape(pres.shapes.LINE, { x: fx + fw / 2, y: sy + 2.75, w: 0, h: 0.5, line: { color: C.accent4, width: 2, endArrowType: "triangle" }, objectName: "arrow-2" });
  s.addText("선형 분류기 → 예측", {
    shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.1, x: fx, y: sy + 3.3, w: fw, h: 0.75,
    fill: { color: C.background2 }, color: C.text1, fontSize: 14, bold: true, align: "center", valign: "middle", margin: 0, objectName: "clf-box",
  });
  text(s, "전역 층 8개 · 지역 층 14개", { x: fx, y: sy + 4.3, w: fw, h: 0.5, fontSize: 12, color: C.accent4, align: "center" });

  // 방식 카드 2 x 3
  const methods = [
    ["B0", "마지막 층만 쓰는 기준선", "2,307"],
    ["F1", "모든 층을 같은 비중으로 평균", "2,307"],
    ["F2", "층마다 가중치 하나를 학습 (대표 방식)", "2,330"],
    ["F3", "마지막 4층 이어붙이기", "9,219"],
    ["F4", "문서마다 층 가중치가 달라지는 게이트", "19,994"],
    ["B0+", "마지막 층 + 2층 MLP, 파라미터를 F4에 맞춘 대조군", "20,075"],
  ];
  const gx = 6.15, gw = (W - M - gx - 0.25) / 2, gh = 1.55, gg = 0.2;
  methods.forEach(([name, desc, params], i) => {
    const x = gx + (i % 2) * (gw + 0.25), y = 1.55 + Math.floor(i / 2) * (gh + gg);
    card(s, x, y, gw, gh, `method-${name}`);
    text(s, name, { x: x + 0.25, y: y + 0.2, w: gw - 0.5, h: 0.45, fontSize: 20, bold: true, color: name === "B0+" ? C.accent2 : C.accent1 });
    text(s, desc, { x: x + 0.25, y: y + 0.68, w: gw - 0.5, h: 0.5, fontSize: 14 });
    text(s, `학습 파라미터 ${params} (MNLI)`, { x: x + 0.25, y: y + gh - 0.38, w: gw - 0.5, h: 0.28, fontSize: 11, color: C.accent4 });
  });
}

// ---------- 4. 데이터와 변인 통제 (+ 판정 규칙 요약) ----------
function slideDesign() {
  const s = content(
    "같은 예산·같은 표본으로 비교하고, 판정 규칙은 미리 고정했다",
    "[본 발표 4/9 · 약 1분]\n" +
      "실험은 세 데이터셋, 다섯 조건입니다. 핵심 비교인 MNLI 고정·전체와 IMDB 길이 비교는 5시드, 나머지는 3시드입니다.\n" +
      "모든 결합 방식에 같은 조건을 적용했습니다. 학습률은 학습셋의 10%로 만든 튜닝 분할로만 고르고, 평가셋은 보지 않았습니다. 학습률 후보 3개, 에폭 상한 40, patience 3으로 튜닝 예산도 같습니다.\n" +
      "그리고 판정 규칙은 결과를 보기 전인 11월 25일에 고정했습니다. 오차율 차이가 시드 표준편차 이상이고, 시드 과반에서 문서 단위 검정이 유의해야 '지지'입니다. 검정 방법은 부록에 있습니다."
  );
  const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
  const rows = [
    [hdr("데이터"), hdr("조건"), hdr("결합 방식"), hdr("시드"), hdr("가설")],
    ["MNLI", "고정 · 전체", "B0 F1 F2 F3 F4 B0+", "5", "H1 H4′"],
    ["MNLI", "고정 · 소량\n(클래스당 1,000건)", "B0 F1 F2", "3", "H2"],
    ["MNLI", "파인튜닝 · 전체", "B0 F4", "3", "H3"],
    ["SST-2", "고정 · 전체", "B0 F1 F2", "3", "H4 (탐색)"],
    ["IMDB", "고정 · L128 / L512 / Lfull", "B0 F1 F2\n(+ F4 · 층 ablation)", "5\n(추가분 3)", "H5a H5b\nH5c (탐색)"],
  ];
  s.addTable(rows, {
    x: M, y: 1.55, w: 7.5, colW: [0.95, 2.25, 2.3, 0.85, 1.15],
    fontSize: 13, color: C.text1, valign: "middle", margin: 0.08,
    border: { type: "solid", pt: 0.75, color: C.accent5 }, fill: { color: C.background1 },
    rowH: [0.45, 0.6, 0.75, 0.6, 0.6, 0.95],
  });
  text(s, "평가셋: MNLI 19,647 (matched 9,815 + mismatched 9,832) · SST-2 872 · IMDB 25,000", {
    x: M, y: 6.2, w: 7.5, h: 0.35, fontSize: 11, color: C.accent4,
  });

  const items = [
    ["1", "학습률은 튜닝 분할로만", "학습셋의 10%로 후보 3개 중 선택. 평가셋은 보지 않는다"],
    ["2", "같은 튜닝 예산", "모든 방식에 에폭 상한 40 · patience 3 · 배치 32"],
    ["3", "같은 표본", "소량 표본은 시드마다 새로 뽑되, 같은 시드 안에서는 모든 방식이 공유"],
    ["4", "판정 규칙 사전 고정 (11/25)", "지지 = 오차율 차이 ≥ 시드 표준편차, 그리고 시드 과반에서 문서 단위 검정 유의"],
  ];
  const ix = 8.55, iw = W - M - ix;
  items.forEach(([n, head, body], i) => {
    const y = 1.55 + i * 1.22;
    s.addText(n, {
      shape: pres.shapes.OVAL, x: ix, y, w: 0.5, h: 0.5, fill: { color: C.accent1 }, color: C.background1,
      fontSize: 16, bold: true, align: "center", valign: "middle", margin: 0, objectName: `ctrl-${n}`,
    });
    text(s, head, { x: ix + 0.7, y: y - 0.02, w: iw - 0.7, h: 0.4, fontSize: 16, bold: true });
    text(s, body, { x: ix + 0.7, y: y + 0.4, w: iw - 0.7, h: 0.7, fontSize: 13, color: C.accent4 });
  });
}

// ---------- 5. 판정 규칙 (부록) ----------
function slideRules() {
  const s = content(
    "판정 규칙은 결과를 보기 전에 고정했다",
    APPENDIX_NOTE +
      "판정 규칙은 본 실험 결과가 나오기 전인 11월 25일에 configs/decision_rules.yaml로 고정했고, 이후 바꾸지 않았습니다.\n" +
      "지지가 되려면 두 조건을 모두 만족해야 합니다. 첫째, 오차율 차이가 시드 간 표준편차 이상이어야 합니다. 과제 안내의 '차이가 표준편차보다 작으면 효과 없음'과 같은 기준입니다. " +
      "둘째, 시드 과반에서 문서 단위 검정이 유의해야 합니다. 시드 표준편차만으로는 평가셋의 흔들림을 못 잡기 때문에, 같은 문서끼리 짝지은 McNemar 검정을 더했습니다. 방향이 틀린 시드는 유의해도 세지 않습니다."
  );
  // 타임라인
  const tl = [
    ["11/25", "판정 규칙 고정", "decision_rules.yaml · locked"],
    ["11/30", "본 실험 완료", "레코드 120개 + 재현 6개"],
    ["12/01", "규칙 그대로 판정", "보고서 확정 (PR #38)"],
  ];
  const ty = 1.55, tw = (CW - 0.6) / 3;
  tl.forEach(([d, head, sub], i) => {
    const x = M + i * (tw + 0.3);
    card(s, x, ty, tw, 1.05, `tl-${i}`, i === 0 ? C.text2 : C.background2);
    const fg = i === 0 ? C.background1 : C.text1;
    text(s, d, { x: x + 0.25, y: ty + 0.15, w: 1.0, h: 0.4, fontSize: 18, bold: true, color: i === 0 ? C.accent5 : C.accent1 });
    text(s, head, { x: x + 1.25, y: ty + 0.15, w: tw - 1.5, h: 0.4, fontSize: 16, bold: true, color: fg });
    text(s, sub, { x: x + 1.25, y: ty + 0.58, w: tw - 1.5, h: 0.35, fontSize: 12, color: i === 0 ? C.accent5 : C.accent4 });
  });

  // 두 조건
  const cy = 3.0, cw = (CW - 1.0) / 2, ch = 2.55;
  const conds = [
    ["① 크기", "오차율 차이 ≥ 시드 표준편차", "두 설정 중 큰 표준편차와 비교한다.\n과제 안내: \"차이가 표준편차보다 작으면 효과 없음\""],
    ["② 일관성", "시드 과반에서 유의 (α = 0.05)", "H1 · H4′ · H5a: 문서 짝 정확 McNemar 검정\nH2 · H3 · H5b: 문서별 이득 차이 정확 부호 검정\n방향이 틀린 시드는 유의해도 세지 않는다"],
  ];
  conds.forEach(([k, head, body], i) => {
    const x = M + i * (cw + 1.0);
    card(s, x, cy, cw, ch, `cond-${i}`);
    text(s, k, { x: x + 0.3, y: cy + 0.25, w: cw - 0.6, h: 0.4, fontSize: 16, bold: true, color: C.accent1 });
    text(s, head, { x: x + 0.3, y: cy + 0.7, w: cw - 0.6, h: 0.5, fontSize: 20, bold: true });
    text(s, body, { x: x + 0.3, y: cy + 1.35, w: cw - 0.6, h: 1.1, fontSize: 13, color: C.accent4 });
  });
  text(s, "그리고", { x: M + cw, y: cy + ch / 2 - 0.25, w: 1.0, h: 0.5, fontSize: 16, bold: true, align: "center", valign: "middle", color: C.accent4 });

  const vy = 5.8;
  pill(s, M, vy + 0.07, 1.35, "support", "rule-support");
  text(s, "두 조건을 모두 만족", { x: M + 1.55, y: vy, w: 4.0, h: 0.5, fontSize: 16, valign: "middle" });
  pill(s, M + 5.9, vy + 0.07, 1.35, "none", "rule-none");
  text(s, "하나라도 미달 (부정적 결과도 그대로 보고)", { x: M + 7.45, y: vy, w: 4.6, h: 0.5, fontSize: 16, valign: "middle" });
}

// ---------- 6. MNLI H1 / H4′ ----------
function slideMnli() {
  const s = content(
    "MNLI: 학습된 층 가중합(F2)이 B0보다 오차율 1.66%p 낮다",
    "[본 발표 5/9 · 약 1분]\n" +
      "MNLI 고정 백본 결과입니다. 대표 방식 F2는 B0보다 오차율이 1.66%p 낮습니다. 시드 표준편차 0.28%p보다 훨씬 크고 다섯 시드 모두 유의해 H1은 지지입니다. " +
      "처음 보는 장르인 mismatched 문서만으로도 1.62%p 개선, H4′도 지지입니다. F2가 B0에 더한 학습 파라미터는 23개뿐입니다.\n" +
      "층을 균등하게 평균한 F1은 오히려 B0보다 2.29%p 나빠서, 이득은 가중치를 학습하는 데서 온다고 보입니다. " +
      "다만 마지막 층에 큰 헤드를 단 대조군 B0+가 F2보다 낮기 때문에, '결합하면 좋아진다'고는 말해도 '그 이득이 결합 덕분'이라고 단정하지는 않습니다."
  );
  const ih = figure(s, "fig1_mnli_methods.png", M, 1.45, 7.7, "MNLI 고정 백본에서 결합 방식별 오차율 막대그래프. F4 39.05%, B0+ 39.57%, F2 41.62%, F3 41.65%, B0 43.27%, F1 45.56%");
  const rx = 8.75, rw = W - M - rx;
  pill(s, rx, 1.5, 1.35, "support", "pill-H1");
  text(s, "H1", { x: rx + 1.5, y: 1.5, w: 1.0, h: 0.36, fontSize: 14, bold: true, valign: "middle" });
  stat(s, rx, 1.85, rw, "−1.66%p", "F2 vs B0: 43.27 → 41.62%\n시드 표준편차 0.28%p · 5/5 시드 유의");
  pill(s, rx, 3.95, 1.35, "support", "pill-H4p");
  text(s, "H4′ mismatched", { x: rx + 1.5, y: 3.95, w: 2.5, h: 0.36, fontSize: 14, bold: true, valign: "middle" });
  stat(s, rx, 4.3, rw, "−1.62%p", "처음 보는 장르: 42.74 → 41.12%\n5/5 시드 유의");

  const by = 1.45 + ih + 0.25, bw = (7.7 - 0.3) / 2, bh = 6.75 - by;
  card(s, M, by, bw, bh, "obs-f1");
  text(s, [
    { text: "균등 평균 F1은 B0보다 2.29%p 나쁘다", options: { bold: true, breakLine: true } },
    { text: "이득은 '섞기'보다 가중치 학습에서 온다는 해석과 일관 (미검정)", options: { fontSize: 13, color: C.accent4 } },
  ], { x: M + 0.25, y: by + 0.18, w: bw - 0.5, h: bh - 0.3, fontSize: 15 });
  card(s, M + bw + 0.3, by, bw, bh, "obs-b0plus");
  text(s, [
    { text: "주의: 대조군 B0+(39.57%)가 F2보다 낮다", options: { bold: true, color: C.accent2, breakLine: true } },
    { text: "이득이 '결합 덕분'이라고는 단정하지 않는다", options: { fontSize: 13, color: C.accent4 } },
  ], { x: M + bw + 0.55, y: by + 0.18, w: bw - 0.5, h: bh - 0.3, fontSize: 15 });
}

// ---------- 7. 학습 곡선 (부록) ----------
function slideCurves() {
  const s = content(
    "학습 곡선: 고정 백본은 F4가 가장 빨리, 파인튜닝은 1–2에폭에서 최저",
    APPENDIX_NOTE +
      "학습 곡선입니다. 왼쪽 고정 백본에서는 F4가 가장 낮은 오차에 가장 먼저 도달하고, B0+는 30에폭 넘게 천천히 내려갑니다. F1은 모든 시드에서 B0보다 높은 곳에서 정체합니다.\n" +
      "오른쪽 파인튜닝에서는 튜닝 오차가 1–2에폭에서 가장 낮고 그 뒤로 오히려 올라갑니다. 그래서 조기 종료가 1–2에폭을 골랐습니다. 에폭 상한을 40으로 넉넉히 둔 이유도, 느리게 수렴하는 B0+ 같은 방식이 덜 학습된 채 끝나 비교가 기울지 않게 하려는 것이었습니다."
  );
  const ih = figure(s, "fig5_learning_curves.png", M, 1.45, 8.6, "학습 곡선 두 패널. (a) 고정 백본 MNLI 결합 방식별 튜닝 오차율 대 에폭, (b) 파인튜닝 B0와 F4의 튜닝 오차율 대 에폭");
  const rx = M + 8.6 + 0.4, rw = W - M - rx;
  const notes = [
    ["(a) 고정 백본", "F4가 가장 낮은 오차에 가장 먼저 도달\nB0+는 30에폭 넘게 천천히 하강\nF1은 모든 시드에서 B0보다 위에서 정체"],
    ["(b) 파인튜닝", "튜닝 오차가 1–2에폭에서 최저, 이후 상승\n조기 종료가 1–2에폭을 선택"],
  ];
  notes.forEach(([h, b], i) => {
    const y = 1.45 + i * 2.35;
    card(s, rx, y, rw, 2.15, `lc-${i}`);
    text(s, h, { x: rx + 0.25, y: y + 0.2, w: rw - 0.5, h: 0.4, fontSize: 16, bold: true, color: C.accent1 });
    text(s, b, { x: rx + 0.25, y: y + 0.7, w: rw - 0.5, h: 1.35, fontSize: 13, paraSpaceAfter: 4 });
  });
  text(s, "에폭 상한 40은 느리게 수렴하는 방식(B0+)이 덜 학습된 채 끝나지 않게 하는 안전장치다. 모든 고정 백본 실행은 상한이 아니라 조기 종료로 멈췄다.", {
    x: M, y: 1.45 + ih + 0.3, w: 8.6, h: 0.8, fontSize: 13, color: C.accent4,
  });
}

// ---------- 8. H3 / H2 ----------
function slideFinetune() {
  const s = content(
    "결합 효과는 파인튜닝하면 사라지고, 소량 데이터에서는 오히려 손해다",
    "[본 발표 6/9 · 약 1분]\n" +
      "H3입니다. 선정 기준으로 자동으로 고른 F4의 이득은 백본 고정에서 4.18%p였는데, 파인튜닝하면 −0.12%p로 사라집니다. 효과 차이 4.30%p는 시드 표준편차 0.30%p보다 훨씬 크고 세 시드 모두 유의해 지지입니다. " +
      "파인튜닝만으로 오차율이 43%대에서 11%대로 내려가므로, 고정 백본의 결합이 파인튜닝을 대신하지는 못합니다.\n" +
      "H2는 '소량에서 결합이 더 유리하다'였는데 결과는 반대입니다. 소량에서 F2 효과는 −1.29%p, 전체에서는 +1.46%p입니다. 가중치를 학습할 데이터가 적어서일 수 있지만 이 실험에서 원인을 검증하지는 않았습니다. 가설이 틀렸다는 것도 그대로 보고합니다."
  );
  const ih = figure(s, "fig2_effects.png", M, 1.45, 7.7, "조건별 결합 효과 막대그래프. 백본 고정 대 파인튜닝의 F4 효과, 전체 대 소량 데이터의 F2 효과");
  const rx = 8.75, rw = W - M - rx;
  pill(s, rx, 1.5, 1.35, "support", "pill-H3");
  text(s, "H3 파인튜닝", { x: rx + 1.5, y: 1.5, w: 2.5, h: 0.36, fontSize: 14, bold: true, valign: "middle" });
  stat(s, rx, 1.85, rw, "4.18 → −0.12%p", "F4 이득: 고정 → 파인튜닝\n차이 4.30%p ≫ 표준편차 0.30 · 3/3 유의", C.accent1, 28);
  pill(s, rx, 3.95, 1.35, "none", "pill-H2");
  text(s, "H2 데이터 양", { x: rx + 1.5, y: 3.95, w: 2.5, h: 0.36, fontSize: 14, bold: true, valign: "middle" });
  stat(s, rx, 4.3, rw, "−1.29%p", "소량 데이터의 F2 효과 (전체는 +1.46%p)\n예상과 반대 방향, 원인은 미검증", C.accent3, 34);

  const by = 1.45 + ih + 0.25;
  card(s, M, by, 7.7, 6.75 - by, "ft-note");
  text(s, [
    { text: "파인튜닝만으로 오차율 43% → 11%대", options: { bold: true, breakLine: true } },
    { text: "고정 백본의 층 결합은 파인튜닝의 대안이 아니다", options: { fontSize: 13, color: C.accent4 } },
  ], { x: M + 0.25, y: by + 0.18, w: 7.2, h: 6.75 - by - 0.3, fontSize: 15 });
}

// ---------- 9. IMDB 입력 길이 ----------
function slideImdb() {
  const s = content(
    "IMDB: 긴 입력의 추가 이득은 512토큰을 넘는 문서에만 있고, 작다",
    "[본 발표 7/9 · 약 1분]\n" +
      "IMDB에서는 입력 길이를 L128, L512, 전체(Lfull)로 바꿨습니다. 왼쪽 그림처럼 L128에서 L512로 가면 모든 방식이 2.6%p쯤 좋아지는데, 이는 입력을 더 본 효과이지 결합과는 무관합니다.\n" +
      "핵심 비교인 L512 → Lfull에서 F2의 이득은 0.34%p로, 표준편차와 비슷하고 유의한 시드가 2개뿐이라 H5a는 효과 없음입니다. " +
      "F2의 이득이 B0의 이득보다 큰지 보는 H5b는 0.39%p, 시드 5개 중 3개가 유의해 규칙상 지지지만 작아서 보수적으로 읽어야 합니다.\n" +
      "오른쪽 그림을 보면 이득은 512토큰을 넘는 문서에 몰려 있습니다. 그런 문서가 전체의 13%뿐이라 전체 평균에서는 희석됩니다."
  );
  const ih = figure(s, "fig3_imdb_length.png", M, 1.45, 7.7, "IMDB 입력 길이 결과. (a) 방식별 L128, L512, Lfull 오차율, (b) 길이 구간별 L512에서 Lfull로의 오차율 이득");
  const rx = 8.75, rw = W - M - rx;
  pill(s, rx, 1.5, 1.35, "none", "pill-H5a");
  text(s, "H5a 긴 입력", { x: rx + 1.5, y: 1.5, w: 2.5, h: 0.36, fontSize: 14, bold: true, valign: "middle" });
  stat(s, rx, 1.85, rw, "+0.34%p", "F2 L512 → Lfull 이득\n표준편차 0.37%p · 2/5 시드 유의", C.accent3);
  pill(s, rx, 3.95, 1.35, "weak", "pill-H5b");
  text(s, "H5b 결합 × 길이", { x: rx + 1.5, y: 3.95, w: 2.6, h: 0.36, fontSize: 14, bold: true, valign: "middle" });
  stat(s, rx, 4.3, rw, "+0.39%p", "F2 이득 − B0 이득\n표준편차 0.33%p · 3/5 시드 유의", C.accent2);

  const by = 1.45 + ih + 0.25;
  card(s, M, by, 7.7, 6.75 - by, "bucket-note");
  text(s, [
    { text: "F2 이득: 512 이하 ≈ 0 · 512–1024 +1.4%p · 1024 초과 +2.1%p", options: { bold: true, breakLine: true } },
    { text: "긴 문서는 전체의 13%(3,278 / 25,000)라 전체 평균에서는 희석된다", options: { fontSize: 13, color: C.accent4 } },
  ], { x: M + 0.25, y: by + 0.18, w: 7.2, h: 6.75 - by - 0.3, fontSize: 15 });
}

// ---------- 10. 층 가중치 ----------
function slideWeights() {
  const s = content(
    "층 가중치: 과제와 입력 길이에 따라 기대는 층이 달라진다",
    "[본 발표 8/9 · 약 45초]\n" +
      "F2가 학습한 층 가중치입니다. 탐색적 가설이라 판정 없이 경향만 말씀드립니다. 시드 일관성 검사는 모든 셀이 통과했습니다.\n" +
      "MNLI는 무게중심이 14.8층, SST-2는 10.0층으로 추론 과제가 더 깊은 층에 기댑니다. IMDB에서는 입력이 길수록 전역 층 비중이 40%에서 63–64%로 늘었습니다. " +
      "다만 가중치가 임베딩·1층·22층에 몰려 있어서, 전역 층 일반의 효과라기보다 이 두 전역 층의 효과일 수 있습니다."
  );
  figure(s, "fig4_layer_weights.png", M, 1.4, 6.3, "F2가 학습한 층별 가중치 히트맵. MNLI, SST-2, IMDB L128, L512, Lfull의 임베딩과 1–22층 가중치");
  const rx = 7.35, rw = W - M - rx;
  pill(s, rx, 1.5, 2.0, "explore", "pill-explore");
  text(s, "시드 일관성 통과: 순위 상관 ≥ 0.90 (기준 0.7), 무게중심 표준편차 ≤ 1.57층 (기준 2.0)", {
    x: rx, y: 2.0, w: rw, h: 0.65, fontSize: 12, color: C.accent4,
  });
  const blocks = [
    ["H4 추론 vs 감성", "무게중심 MNLI 14.8층 · SST-2 10.0층\n전역 층 비중 MNLI 21% · SST-2 47% (균등 36%)"],
    ["H5c 입력 길이", "전역 층 비중 L128 40% → L512 63% → Lfull 64%\nF4: 문서 길이와 전역 비중의 순위 상관 0.85"],
    ["주의", "가중치는 임베딩 · 1층 · 22층에 집중\n전역 층 일반이 아니라 이 두 층의 효과일 수 있다"],
  ];
  blocks.forEach(([h, b], i) => {
    const y = 2.85 + i * 1.3;
    card(s, rx, y, rw, 1.15, `lw-${i}`);
    text(s, h, { x: rx + 0.25, y: y + 0.12, w: rw - 0.5, h: 0.35, fontSize: 15, bold: true, color: i === 2 ? C.accent2 : C.accent1 });
    text(s, b, { x: rx + 0.25, y: y + 0.5, w: rw - 0.5, h: 0.6, fontSize: 13 });
  });
}

// ---------- 11. 효율 (부록) ----------
function slideEfficiency() {
  const s = content(
    "결합 헤드는 수천~2만 개 파라미터, 층 벡터는 한 번만 추출한다",
    APPENDIX_NOTE +
      "효율입니다. F2는 B0에 파라미터 23개만 더해 오차율을 1.66%p 낮췄습니다. F4와 B0+는 2만 개 수준이고, 파인튜닝은 약 1억 5천만 개 전체를 학습합니다.\n" +
      "백본을 고정하면 층 벡터를 한 번만 추출해 캐시하면 됩니다. 다섯 개 캐시를 모두 추출하는 데 약 7분 20초가 걸렸고, 이후 모든 결합 방식과 시드가 이 캐시를 공유합니다. " +
      "학습 시간은 조기 종료 시점이 실행마다 달라 편차가 크기 때문에 효율 비교가 아니라 기록용으로만 보시면 됩니다."
  );
  const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
  const hl = (t) => ({ text: t, options: { bold: true, color: C.accent1 } });
  const rows = [
    [hdr("MNLI 조건 · 방식"), hdr("오차율 (%)"), hdr("학습 파라미터"), hdr("학습 시간 (초)")],
    ["고정 · B0", "43.27 ± 0.20", "2,307", "149"],
    [hl("고정 · F2"), hl("41.62 ± 0.28"), hl("2,330"), "145"],
    ["고정 · F4", "39.05 ± 0.17", "19,994", "198"],
    ["고정 · B0+", "39.57 ± 0.35", "20,075", "314"],
    ["파인튜닝 · B0", "11.78 ± 0.08", "149,016,579", "2,587"],
    ["파인튜닝 · F4", "11.90 ± 0.35", "149,034,266", "2,805"],
  ];
  s.addTable(rows, {
    x: M, y: 1.55, w: 7.7, colW: [2.1, 1.9, 2.0, 1.7],
    fontSize: 14, color: C.text1, valign: "middle", margin: 0.08,
    border: { type: "solid", pt: 0.75, color: C.accent5 }, fill: { color: C.background1 },
    rowH: 0.55, align: "left",
  });
  text(s, "학습 시간은 조기 종료 시점이 달라 편차가 크므로 효율 비교가 아니라 기록용이다. 층 벡터 추출 시간은 포함하지 않는다.", {
    x: M, y: 5.6, w: 7.7, h: 0.7, fontSize: 12, color: C.accent4,
  });
  const rx = 8.75, rw = W - M - rx;
  stat(s, rx, 1.5, rw, "+23개", "F2가 B0에 더하는 학습 파라미터\n오차율은 1.66%p 감소", C.accent1);
  stat(s, rx, 3.7, rw, "7분 20초", "층 벡터 추출 전체 (캐시 5개, 439.69초)\n모든 결합 방식 · 시드가 공유", C.text2);
}

// ---------- 12. 재현 트랙 (부록) ----------
function slideReproduction() {
  const s = content(
    "재현 트랙: MNLI는 공개 수치와 0.2%p 이내로 재현했다",
    APPENDIX_NOTE +
      "베이스라인 재현입니다. 논문의 분류 헤드와 학습률·감쇠·에폭으로 백본 전체를 파인튜닝해 세 번 돌렸습니다. MNLI matched 오차율은 11.07%로 공개 수치 10.9%와 0.17%p 차이입니다.\n" +
      "SST-2는 5.01%로 공개 수치 4.0%보다 1.0%p 높습니다. 평가셋이 872문서라 1%p가 약 9문서이고, 논문은 설정을 탐색해 최고 점수를 골랐지만 저희는 고정 설정의 3회 평균이라 같은 조건은 아닙니다. 그래도 차이의 원인은 검증하지 않았다는 점을 그대로 말씀드립니다.\n" +
      "재현 트랙은 본 실험과 분류 헤드·스케줄러 등 조건이 달라서 본 실험 표와 판정에는 섞지 않았습니다."
  );
  const cards = [
    ["MNLI matched", "11.07%", "± 0.14 · 시드 0–2", "공개 10.9%", "+0.17%p", C.accent1],
    ["SST-2", "5.01%", "± 0.48 · 시드 0–2", "공개 4.0%", "+1.01%p", C.accent2],
  ];
  const cw = 3.55;
  cards.forEach(([name, ours, sd, pub, diff, col], i) => {
    const x = M + i * (cw + 0.3), y = 1.55, h = 4.0;
    card(s, x, y, cw, h, `repro-${i}`);
    text(s, name, { x: x + 0.3, y: y + 0.25, w: cw - 0.6, h: 0.4, fontSize: 16, bold: true });
    text(s, "우리 오차율", { x: x + 0.3, y: y + 0.85, w: cw - 0.6, h: 0.3, fontSize: 12, color: C.accent4 });
    text(s, ours, { x: x + 0.3, y: y + 1.15, w: cw - 0.6, h: 0.8, fontSize: 44, bold: true, color: col });
    text(s, sd, { x: x + 0.3, y: y + 1.95, w: cw - 0.6, h: 0.3, fontSize: 12, color: C.accent4 });
    text(s, pub, { x: x + 0.3, y: y + 2.6, w: cw - 0.6, h: 0.4, fontSize: 16 });
    text(s, `차이 ${diff}`, { x: x + 0.3, y: y + 3.1, w: cw - 0.6, h: 0.5, fontSize: 20, bold: true, color: col });
  });
  const rx = M + 2 * cw + 0.9, rw = W - M - rx;
  const pts = [
    ["논문 값", "헤드 · 학습률 · 가중치 감쇠 · 에폭"],
    ["우리가 고른 관행 값", "배치 32 · warmup 0.06 · linear 스케줄러 · 시드 0–2"],
    ["평가", "조기 종료 없이 마지막 모델 평가 (평가셋으로 에폭을 고르지 않음)"],
    ["SST-2 격차", "평가셋 872문서(1%p ≈ 9문서). 논문은 설정을 탐색해 최고 점수를 골라 같은 조건이 아니다. 원인은 미검증"],
  ];
  pts.forEach(([h, b], i) => {
    const y = 1.55 + i * 1.05;
    text(s, h, { x: rx, y, w: rw, h: 0.35, fontSize: 15, bold: true, color: C.accent1 });
    text(s, b, { x: rx, y: y + 0.37, w: rw, h: 0.65, fontSize: 13 });
  });
  text(s, "본 실험과 분류 헤드 · 스케줄러 · 에폭이 다른 조건이므로 본 실험 표와 판정에는 섞지 않았다.", {
    x: M, y: 5.85, w: CW, h: 0.45, fontSize: 13, color: C.accent4,
  });
}

// ---------- 13. 한계 (부록) ----------
function slideLimits() {
  const s = content(
    "한계: 이 결과로 주장하지 않는 것",
    APPENDIX_NOTE +
      "한계 네 가지입니다. 첫째, B0+는 파라미터 수만 맞췄고 형태가 다릅니다. F4와 B0+의 격차 0.52%p는 시드 변동 수준이라 '결합 자체의 효과'는 확정하지 못했습니다.\n" +
      "둘째, H5a·H5b의 효과는 표준편차와 비슷한 크기이고, 가설 사이의 다중 비교 보정은 하지 않았습니다. 보정하면 H5b는 유의하지 않을 수 있습니다.\n" +
      "셋째, 백본은 하나뿐이고 SST-2 평가셋은 작으며, 파인튜닝은 MNLI의 B0와 F4만 돌렸습니다.\n" +
      "넷째, 층 가중치는 층별 독립 기여가 아니고, H2의 원인이나 F4에서 길이가 원인인지는 검증하지 않았습니다."
  );
  const items = [
    ["B0+ 대조군의 형태", "파라미터 수만 F4와 같고 형태(2층 MLP)가 다르다. F4 − B0+ 격차 0.52%p는 시드 변동 수준이라 '결합 자체의 효과'는 확정하지 못했다."],
    ["작은 효과와 보정", "H5a · H5b의 효과는 시드 표준편차와 비슷하다. 가설 사이 다중 비교 보정은 하지 않았고, 보정하면 H5b는 유의하지 않을 수 있다."],
    ["범위", "백본은 ModernBERT-base 하나. SST-2 평가셋은 872문서, 파인튜닝은 MNLI의 B0 · F4만 3시드."],
    ["해석의 범위", "층 가중치는 층별 독립 기여가 아니다(지역 층이 앞 전역 층의 출력을 받는다). H2의 원인, F4에서 길이의 인과는 검증하지 않았다."],
  ];
  const gw = (CW - 0.3) / 2, gh = 2.4;
  items.forEach(([h, b], i) => {
    const x = M + (i % 2) * (gw + 0.3), y = 1.55 + Math.floor(i / 2) * (gh + 0.3);
    card(s, x, y, gw, gh, `limit-${i}`);
    s.addText(String(i + 1), {
      shape: pres.shapes.OVAL, x: x + 0.3, y: y + 0.3, w: 0.5, h: 0.5, fill: { color: C.accent2 }, color: C.background1,
      fontSize: 16, bold: true, align: "center", valign: "middle", margin: 0, objectName: `limit-n-${i}`,
    });
    text(s, h, { x: x + 1.0, y: y + 0.3, w: gw - 1.3, h: 0.5, fontSize: 18, bold: true, valign: "middle" });
    text(s, b, { x: x + 0.3, y: y + 1.0, w: gw - 0.6, h: gh - 1.2, fontSize: 14 });
  });
}

// ---------- 14. 결론 (+ 재현 · 한계 요약) ----------
function slideConclusion() {
  const s = addSlide("DARK");
  s.addText("결론", { placeholder: "title" });
  s.addText(
    [
      { text: "백본을 고정하면, 학습된 층 결합은 마지막 층보다 안정적으로 낫다 (H1 · H4′)", options: { bullet: true, breakLine: true } },
      { text: "파인튜닝하면 그 이득은 사라지고 (H3), 소량 데이터에서는 오히려 손해다 (H2)", options: { bullet: true, breakLine: true } },
      { text: "긴 입력의 추가 이득은 있더라도 작다 (H5a 효과 없음, H5b 약한 지지)", options: { bullet: true, breakLine: true } },
      { text: "한계: '결합 자체의 효과'를 주장하려면 F4가 대조군 B0+를 확실히 넘는 증거가 더 필요하다", options: { bullet: true, breakLine: true } },
      { text: "베이스라인 재현: 논문 설정 파인튜닝이 MNLI 공개 수치와 0.2%p 이내 (11.07% vs 10.9%)", options: { bullet: true } },
    ],
    { placeholder: "body", fontSize: 17, paraSpaceAfter: 8, color: C.background1 }
  );
  s.addText("감사합니다 · 질문 받겠습니다", {
    isTextBox: true, x: M, y: 6.5, w: CW, h: 0.5, fontSize: 18, bold: true, color: C.accent5, margin: 0, objectName: "qa",
  });
  s.addNotes(
    "[본 발표 9/9 · 약 50초]\n" +
      "정리하면, 백본을 고정한 상태에서는 학습된 층 결합이 마지막 층보다 안정적으로 낫습니다. 하지만 파인튜닝하면 그 이득은 사라지고, 소량 데이터에서는 오히려 손해였습니다. 긴 입력의 추가 이득은 작습니다.\n" +
      "한계로, 더 큰 헤드를 단 대조군 B0+가 F2를 넘었기 때문에 '결합 자체의 효과'를 주장하려면 추가 증거가 필요합니다. " +
      "끝으로 실험 환경이 제대로 동작하는지 확인하려고 논문 설정 그대로 파인튜닝도 재현했고, MNLI는 공개 수치와 0.2%p 이내였습니다. 판정 규칙, 학습 곡선, 효율, 재현, 한계 전체는 부록에 있습니다. 감사합니다."
  );
}

// ---------- 부록 구분 장 ----------
function slideAppendixDivider() {
  const s = addSlide("DARK");
  s.addText("부록", { placeholder: "title" });
  s.addText(
    [
      { text: "질의응답용 자료", options: { breakLine: true } },
      { text: " ", options: { breakLine: true, fontSize: 10 } },
      { text: "A1 판정 규칙 상세 · A2 학습 곡선 · A3 효율 · A4 재현 트랙 · A5 한계 전체", options: { fontSize: 16 } },
    ],
    { placeholder: "body" }
  );
  s.addNotes(APPENDIX_NOTE + "본 발표는 앞 장(결론)에서 끝난다. 질문에 맞는 부록 장으로 바로 이동한다.");
}

// ---------- 슬라이드 순서 ----------
const MAIN_SLIDES = [slideCover, slideSummary, slideMethods, slideDesign, slideMnli, slideFinetune, slideImdb, slideWeights, slideConclusion];
const APPENDIX_SLIDES = [slideRules, slideCurves, slideEfficiency, slideReproduction, slideLimits];
MAIN_SLIDES.forEach((f) => f());
slideAppendixDivider();
inAppendix = true;
APPENDIX_SLIDES.forEach((f) => f());

// 한글은 테마의 동아시아 글꼴(<a:ea>)로 그려진다. pptxgenjs는 이 칸을 비워 두므로(typeface="")
// 열어 보는 기기마다 다른 대체 글꼴이 쓰인다. 제목·본문 글꼴을 ea 칸에도 넣는다.
async function setEastAsianThemeFont(file, head, body) {
  const JSZip = require("jszip");
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const themes = Object.keys(zip.files).filter((n) => /^ppt\/theme\/theme\d+\.xml$/.test(n));
  for (const name of themes) {
    let xml = await zip.file(name).async("string");
    xml = xml
      .replace(/(<a:majorFont>(?:(?!<\/a:majorFont>).)*?)<a:ea typeface="[^"]*"\/>/s, `$1<a:ea typeface="${head}"/>`)
      .replace(/(<a:minorFont>(?:(?!<\/a:minorFont>).)*?)<a:ea typeface="[^"]*"\/>/s, `$1<a:ea typeface="${body}"/>`);
    zip.file(name, xml, { createFolders: false });
  }
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (process.env.PPTX_SKILL_DIR) {
    const { applyTheme } = require(path.join(process.env.PPTX_SKILL_DIR, "scripts", "apply_theme.js"));
    await applyTheme(OUT, THEME);
  } else {
    console.warn("PPTX_SKILL_DIR not set: theme colors not written (scheme colors fall back to Office defaults)");
  }
  await setEastAsianThemeFont(OUT, THEME.headFontFace, THEME.bodyFontFace);
  console.log(`wrote ${OUT}`);
})();
