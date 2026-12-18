"""
Check that the years used in a refusal-test file really are absent from a report.

A refusal test is only valid if the report does not contain the asked-for year.
This lists every "FY YYYY-YY" year in the question file and searches the PDF text.

Usage (from the project root):
  python evaluation/check_years_absent.py BRSR202425.pdf
  python evaluation/check_years_absent.py BRSR202425.pdf --dataset evaluation/hard_abstention_questions.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ingest import extract_pdf_pages  # noqa: E402

YEAR = re.compile(r"\b(20\d{2})-(\d{2})\b")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf")
    ap.add_argument("--dataset", default=str(ROOT / "evaluation" / "hard_abstention_questions.json"))
    args = ap.parse_args()

    questions = json.loads(Path(args.dataset).read_text(encoding="utf-8"))["questions"]
    pages = extract_pdf_pages(args.pdf)
    text = " ".join(t for _, t in pages)

    problems = 0
    for q in questions:
        if q.get("answerable"):
            continue
        for start, end in YEAR.findall(q["question"]):
            year = f"{start}-{end}"
            hits = [n for n, t in pages if year in t]
            if hits:
                problems += 1
                print(f"{q['id']}: {year} appears on pages {hits} -> not a valid refusal test")
            else:
                print(f"{q['id']}: {year} absent -> OK")
    print("All refusal years are absent." if problems == 0 else f"{problems} question(s) need a different year.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
