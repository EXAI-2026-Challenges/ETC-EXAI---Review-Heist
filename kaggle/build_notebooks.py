"""Build kaggle/<name>.ipynb from kaggle/src/<name>.py (percent format: '# %%' starts a code cell,
'# %% [markdown]' a markdown cell whose lines are '# '-prefixed). The .py sources are what gets
reviewed and linted; the notebooks are generated.

Usage: python kaggle/build_notebooks.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cells(src: str) -> list[dict]:
    out = []
    for block in src.split("\n# %%")[1:]:
        head, _, body = block.partition("\n")
        body = body.strip("\n")
        if head.strip() == "[markdown]":
            lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in body.splitlines()]
            out.append({"cell_type": "markdown", "metadata": {},
                        "source": [ln + "\n" for ln in lines[:-1]] + lines[-1:]})
        else:
            lines = body.splitlines(keepends=True)
            out.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                        "outputs": [], "source": lines})
    return out


def main() -> None:
    for src in sorted((HERE / "src").glob("*.py")):
        nb = {"cells": cells("\n" + src.read_text()), "nbformat": 4, "nbformat_minor": 5,
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                          "name": "python3"},
                           "language_info": {"name": "python"}}}
        out = HERE / f"{src.stem}.ipynb"
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
        print(f"{out.relative_to(HERE.parent)}: {len(nb['cells'])} cells")


if __name__ == "__main__":
    main()
