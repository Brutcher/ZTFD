from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "论文编写" / "ZTFD_paper_draft.md"


def main() -> None:
    text = MD_PATH.read_text(encoding="utf-8")

    def repl(match: re.Match[str]) -> str:
        number = int(match.group(1))
        return f"\\tag{{{number}}}\\label{{eq:ztfd-{number:02d}}}"

    text = re.sub(r"\\tag\{(\d+)\}\\label\{[^}]+\}", repl, text)
    MD_PATH.write_text(text, encoding="utf-8")

    labels = re.findall(r"\\label\{([^}]+)\}", text)
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    print(f"labels={len(labels)}")
    print(f"duplicates={duplicates}")


if __name__ == "__main__":
    main()
