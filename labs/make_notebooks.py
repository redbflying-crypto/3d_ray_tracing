"""Turn each lab script into a step-by-step Jupyter notebook in labs/notebooks/.

    python labs/make_notebooks.py            # write the notebooks (no outputs)

The lab .py files stay the single source of truth: re-run this after editing one.
Each notebook has, in order: the lab's introduction, a setup cell, the lab's imports,
then for every experiment its description, a "predict first" prompt, its helper code,
its function, and the cell that runs it, and finally a PASS/FAIL summary and the
exercises from labs/README.md.
"""
import ast
import re
from pathlib import Path

import nbformat as nbf

LABS = Path(__file__).resolve().parent
OUT = LABS / "notebooks"
DASHES = re.compile(r"^#\s*[-=]{10,}\s*$")

SETUP = '''# Setup: make the lab modules importable and show saved images inline.
import sys
from pathlib import Path
from IPython.display import Image, display

LABS = next(p for p in (Path.cwd(), Path.cwd().parent, Path.cwd() / "labs")
            if (p / "rtlab.py").exists())
if str(LABS) not in sys.path:
    sys.path.insert(0, str(LABS))

import rtlab

if not getattr(rtlab.save_image, "_inline", False):
    _save_image = rtlab.save_image

    def save_image(*args, **kwargs):
        path = _save_image(*args, **kwargs)
        if str(path).endswith(".png"):
            display(Image(filename=str(path)))
        return path
    save_image._inline = True
    rtlab.save_image = save_image

rtlab.RESULTS.clear()   # PASS/FAIL checks are collected here
print("Ready: lab code loaded from the", LABS.name, "folder")'''

SUMMARY = '''ok = sum(passed for passed, _ in rtlab.RESULTS)
print(f"{ok}/{len(rtlab.RESULTS)} checks passed")
for passed, msg in rtlab.RESULTS:
    if not passed:
        print("  FAILED:", msg)'''


def clean(lines):
    """Drop dashed separator comments and surrounding blank lines."""
    lines = [l for l in lines if not DASHES.match(l)]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def experiments(doc):
    """{'3.1': 'Is `normal + ...` cosine-weighted? ...'} from the module docstring."""
    items, cur = {}, None
    block = doc.split("Experiments", 1)[1].split("\nRun:", 1)[0] if "Experiments" in doc else ""
    for line in block.splitlines():
        m = re.match(r"\s+(\d\.\d)\s+(.*)", line)
        if m:
            cur = m.group(1)
            items[cur] = m.group(2).strip()
        elif cur and line.strip():
            items[cur] += " " + line.strip()
    return items


def readme_parts():
    text = (LABS / "README.md").read_text(encoding="utf-8")
    heads, ex = {}, {}
    for line in text.splitlines():
        m = re.match(r"\|\s*\[`lab(\d)_\w+\.py`\]\([^)]*\)\s*\|.*?\|.*?\|(.*?)\|", line)
        if m:
            heads[int(m.group(1))] = m.group(2).strip()
    for m in re.finditer(r"\*\*Lab (\d)\*\*\n((?:- .*\n(?:  .*\n)*)+)", text):
        ex[int(m.group(1))] = m.group(2).strip()
    return heads, ex


def build(path, heads, exercises):
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src)
    n = int(re.match(r"lab(\d)", path.name).group(1))
    doc = ast.get_docstring(tree) or ""
    title, _, intro = doc.partition("\n")
    exps = experiments(doc)
    intro = intro.split("\nRun:", 1)[0].strip()
    intro_md = re.sub(r"(?m)^Experiments\n(?:.*\n?)*", "", intro).strip()

    # main(): group its statements; each group ends with the call to one exp_ function
    main = next(nd for nd in tree.body if isinstance(nd, ast.FunctionDef) and nd.name == "main")
    runs, pending = {}, []
    for st in main.body:
        seg = "\n".join(l[4:] if l.startswith("    ") else l
                        for l in lines[st.lineno - 1:st.end_lineno])
        pending.append(seg)
        called = [c.func.id for c in ast.walk(st)
                  if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id.startswith("exp_")]
        if called:
            runs[called[0]] = "\n".join(pending)
            pending = []

    nb = nbf.v4.new_notebook()
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [md(f"# {title.strip()}\n\n{intro_md}\n\n"
                f"**Headline result:** {heads.get(n, '')}\n\n"
                "**How to use this notebook.** Run the cells from top to bottom with "
                "<kbd>Shift</kbd>+<kbd>Enter</kbd>. Before each *Run it* cell, write down what you "
                "expect, then compare it with what the lab measures. For every `[PASS]` or `[FAIL]`, "
                "explain the number in your own words. The code is the same as "
                f"`labs/{path.name}`; edit a constant and re-run a cell to see what changes."),
             md("## Setup"), code(SETUP)]

    body = [nd for nd in tree.body
            if not (isinstance(nd, ast.Expr) and isinstance(getattr(nd, "value", None), ast.Constant))
            and not (isinstance(nd, ast.FunctionDef) and nd.name == "main")
            and not (isinstance(nd, ast.If) and "__name__" in ast.unparse(nd.test))]
    prev_end = (tree.body[0].end_lineno if isinstance(tree.body[0], ast.Expr) else 0)
    imports, helpers, first_import = [], [], True
    for nd in body:
        seg = clean(lines[prev_end:nd.end_lineno])
        prev_end = nd.end_lineno
        if isinstance(nd, (ast.Import, ast.ImportFrom)) and not helpers:
            imports.append(seg)
            continue
        if imports and first_import:
            cells += [md("## Imports\nThe lab's toolkit (`rtlab.py`) and NumPy."), code("\n\n".join(imports))]
            first_import = False
        if isinstance(nd, ast.FunctionDef) and nd.name.startswith("exp_"):
            ids = re.findall(r"(\d)_(\d)", nd.name)
            keys = [f"{a}.{b}" for a, b in ids]
            heading = " + ".join(keys)
            desc = " ".join(exps.get(k, "") for k in keys).strip()
            cells.append(md(f"## Experiment {heading}\n\n{desc}"))
            if helpers:
                cells += [md("Helper code this experiment uses:"), code("\n\n\n".join(helpers))]
                helpers = []
            cells.append(code(seg))
            if nd.name in runs:
                cells += [md(f"**Predict first:** what will experiment {heading} show? "
                             "Write it down, then run the next cell."), code(runs[nd.name])]
        else:
            helpers.append(seg)
    if helpers:
        cells += [md("More helper code:"), code("\n\n\n".join(helpers))]
    cells += [md("## Summary\nEvery `check()` the lab made, counted."), code(SUMMARY)]
    if n in exercises:
        cells.append(md("## Exercises\n\n" + exercises[n]))
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    heads, exercises = readme_parts()
    for p in sorted(LABS.glob("lab[0-9]_*.py")):
        nb = build(p, heads, exercises)
        dest = OUT / p.with_suffix(".ipynb").name
        nbf.write(nb, dest)
        print(f"{dest.relative_to(LABS.parent)}: {len(nb.cells)} cells")
