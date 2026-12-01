"""Render docs/report/final-report.md to an A4 PDF with a headless Chrome/Edge.

Usage:
    python scripts/build_report_pdf.py --overwrite
    python scripts/build_report_pdf.py --browser "<path to chrome.exe or msedge.exe>"

An existing PDF is never replaced without ``--overwrite``.
The Markdown is turned into HTML with markdown-it-py (the ``ml`` extra), styled for print,
and printed by the browser so that Korean text, tables and the report figures keep their layout.
The page count is printed so the 4-6 page limit of T-09b can be checked.
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO / "docs" / "report" / "final-report.md"
BROWSER_CANDIDATES = (
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
    "google-chrome",
    "chromium",
    "msedge",
)

CSS = """
/* Readability first: page count is allowed to grow (T-09b asks 4-6 pages, see the plan). */
@page { size: A4; margin: 20mm 20mm 20mm 20mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  font-family: "Noto Sans KR", "Malgun Gothic", "NanumGothic", sans-serif;
  font-size: 10.2pt; line-height: 1.6; color: #111; background: #fff; margin: 0;
  word-break: keep-all; overflow-wrap: break-word;
}
h1 { font-size: 17pt; margin: 0 0 8pt; line-height: 1.35; }
h2 { font-size: 13.5pt; margin: 20pt 0 8pt; border-bottom: 0.8pt solid #999; padding-bottom: 4pt;
     break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14pt 0 5pt; break-after: avoid; }
p { margin: 6pt 0; text-align: left; }
li { margin: 4pt 0; text-align: left; }
ul, ol { margin: 6pt 0; padding-left: 18pt; }
li > ul { margin: 3pt 0 4pt; }
hr { border: 0; border-top: 0.6pt solid #bbb; margin: 10pt 0; }
code { font-family: Consolas, "D2Coding", monospace; font-size: 9pt; background: #f2f2f2;
       padding: 0 2pt; border-radius: 2pt; word-break: normal; overflow-wrap: anywhere; }
table { border-collapse: collapse; margin: 4pt 0 12pt; font-size: 8.8pt; line-height: 1.45;
        break-inside: avoid; }
th, td { border: 0.5pt solid #aaa; padding: 3.5pt 6pt; vertical-align: top; }
td:first-child { white-space: nowrap; }
th { background: #eee; }
/* Keep a table title ("표 1. ...") on the same page as its table. */
p:has(+ table) { break-after: avoid; margin-bottom: 3pt; }
img { display: block; margin: 8pt auto 3pt; max-width: 82%; break-inside: avoid; }
img[src$="fig4_layer_weights.png"] { max-width: 70%; }
p:has(> img) { text-align: center; margin: 2pt 0; break-inside: avoid; break-after: avoid; }
.caption { text-align: center; font-size: 9pt; color: #333; margin: 0 0 12pt; }
"""


def find_browser(explicit: str | None) -> str:
    for candidate in ([explicit] if explicit else []) + list(BROWSER_CANDIDATES):
        if candidate and (Path(candidate).is_file() or shutil.which(candidate)):
            return candidate
    raise SystemExit("no Chrome/Edge found; pass --browser <path>")


def markdown_to_html(text: str, base_dir: Path, title: str) -> str:
    try:
        from markdown_it import MarkdownIt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit("markdown-it-py is required (pip install markdown-it-py)") from exc
    body = MarkdownIt("commonmark", {"html": False}).enable("table").render(text)
    # Keep "mean ± SD" together so table cells wrap only between values.
    body = body.replace(" ± ", " ± ")
    # Show each figure's alt text as a caption under the image.
    body = re.sub(
        r'<p><img src="([^"]+)" alt="([^"]*)" ?/?></p>',
        lambda m: (
            f'<p><img src="{m.group(1)}" alt="{m.group(2)}"></p>'
            f'<p class="caption">{m.group(2)}</p>'
        ),
        body,
    )
    return (
        "<!doctype html><html lang='ko'><head><meta charset='utf-8'>"
        f"<base href='{base_dir.as_uri()}/'><title>{html.escape(title)}</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )


def count_pages(pdf: Path) -> int:
    data = pdf.read_bytes()
    counts = [int(n) for n in re.findall(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", data)]
    if counts:
        return max(counts)
    return len(re.findall(rb"/Type\s*/Page\b(?!s)", data))


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=None, help="default: <source>.pdf")
    parser.add_argument("--browser", default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the PDF if it already exists (default: refuse)",
    )
    args = parser.parse_args(argv)

    source = args.source.resolve()
    output = (args.output or source.with_suffix(".pdf")).resolve()
    if output.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite {output}; pass --overwrite to replace it")
    text = source.read_text(encoding="utf-8")
    title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), source.stem)
    browser = find_browser(args.browser)

    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "report.html"
        page.write_text(markdown_to_html(text, source.parent, title), encoding="utf-8")
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                "--allow-file-access-from-files",
                f"--user-data-dir={Path(tmp) / 'profile'}",
                f"--print-to-pdf={output}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
    if not output.is_file():
        raise SystemExit(f"the browser did not write {output}")
    print(f"[report-pdf] wrote {output} ({count_pages(output)} pages)")


if __name__ == "__main__":
    main(sys.argv[1:])
