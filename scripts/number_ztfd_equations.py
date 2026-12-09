from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "论文编写" / "ZTFD_paper_draft.md"


def equation_label(index: int, body: str) -> str:
    compact = " ".join(body.split())
    if "Y = {" in compact and "hat{b}" in compact:
        return "eq:prediction-set"
    if "R_i=" in compact:
        return "eq:roi-feature"
    if "D(u)=" in compact:
        return "eq:attention-decision"
    if "Z_c^{spa}" in compact:
        return "eq:spatial-zentropy"
    if "Z_c^{part}" in compact:
        return "eq:part-zentropy"
    if "Z_c^{ins}" in compact:
        return "eq:instance-zentropy"
    if "w_c=" in compact:
        return "eq:channel-weight"
    if "v_i =" in compact:
        return "eq:instance-pooling"
    if "bar{p}" in compact and "vis" in compact:
        return "eq:mean-visual-prototype"
    if "A_{m,i}" in compact:
        return "eq:sinkhorn-assignment"
    if "s_m^n" in compact and "leftarrow" in compact:
        return "eq:subprototype-update"
    if "alpha_m" in compact:
        return "eq:subprototype-weight"
    if "P_{vis}" in compact and "sum" in compact:
        return "eq:visual-prototype"
    if "mu =" in compact and "mathcal{E}" in compact:
        return "eq:text-center"
    if "tilde{e}" in compact:
        return "eq:text-decentering"
    if "widehat{e}" in compact:
        return "eq:text-pca-removal"
    if "P_{txt}" in compact:
        return "eq:text-prototype"
    if "Z_{vis}" in compact and "Z_{txt}" in compact:
        return "eq:projection"
    if "a_{n,m}" in compact:
        return "eq:text-guided-attention"
    if "H_{vis}^{txt" in compact:
        return "eq:text-guided-visual-context"
    if "g_n=" in compact:
        return "eq:fusion-gate"
    if "P_{TGV}" in compact and "H_{vis}" in compact:
        return "eq:text-guided-visual-prototype"
    if "s_{j,n}" in compact:
        return "eq:prototype-classification"
    if "hat{\\sigma}" in compact or "hat{y}" in compact:
        return "eq:prediction-output"
    if "mathcal{C}_{match}" in compact:
        return "eq:hungarian-cost"
    if "mathcal{L} =" in compact and "lambda" in compact:
        return "eq:training-loss"
    if "mathcal{L}_{rel}" in compact:
        return "eq:relational-alignment"
    return f"eq:ztfd-{index:02d}"


def is_numbered(body: str) -> bool:
    return "\\tag{" in body or "\\label{" in body or "\\begin{equation" in body


def convert_display_math(match: re.Match[str], counter: list[int]) -> str:
    body = match.group(1).strip()
    if is_numbered(body):
        return match.group(0)
    counter[0] += 1
    index = counter[0]
    label = equation_label(index, body)
    return (
        "\\begin{equation}\n"
        f"\\tag{{{index}}}\\label{{{label}}}\n"
        f"{body}\n"
        "\\end{equation}"
    )


def main() -> None:
    text = MD_PATH.read_text(encoding="utf-8")
    counter = [0]
    # Match display math blocks delimited by lines containing only $$.
    pattern = re.compile(r"(?ms)^\$\$\s*\n(.*?)\n\$\$\s*$")
    converted = pattern.sub(lambda m: convert_display_math(m, counter), text)
    MD_PATH.write_text(converted, encoding="utf-8")
    print(f"numbered_equations={counter[0]}")


if __name__ == "__main__":
    main()
