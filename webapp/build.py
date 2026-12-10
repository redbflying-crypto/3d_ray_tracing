"""Build the web-app's content files from the course sources.

    python webapp/build.py

Reads the lecture deck in lecture/ (slides + speaker notes), the corrected lessons
in docs/, and the Python labs (source, README, the recorded runs in labs/recorded/
and the images in labs/out/), and writes webapp/content/*.json and webapp/img/.
Re-run after changing any of them. To refresh a recorded run:
    python -X utf8 labs/lab3_monte_carlo.py > labs/recorded/lab3.txt
"""
import json
import re
import shutil
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "webapp"
DECK = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "lecture"
REC = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "labs" / "recorded"
CONTENT, IMG = WEB / "content", WEB / "img"
CONTENT.mkdir(exist_ok=True)
IMG.mkdir(exist_ok=True)

BLOBS = {  # deck asset id -> image file in labs/out
    "4135caae49fa18812aa55f57693e60a2": "lecture_gamma_none.png",
    "369c7c97adf14513bb444deae918fa2b": "lecture_gamma_srgb.png",
    "c4e58e34bf0f3dedf7d0a213fd5fe37e": "lecture_rtiow_hero.png",
    "4dedcc11a66e441a12a3f3b3c98dfca6": "lab5_heatmap_course.png",
    "3f5765f494a66400a661686f12863a93": "lab5_heatmap_sah.png",
}


# ---- slides ----------------------------------------------------------------
deck = json.loads((DECK / "deck.json").read_text(encoding="utf-8"))
starts = {v["start"]: v["description"] for v in deck["sections"].values()}
slides, part = [], ""
for sid in deck["order"]:
    raw = (DECK / "slides" / f"{sid}.html").read_text(encoding="utf-8")
    m = re.search(r"<aside>(.*?)</aside>", raw, flags=re.S)
    notes = m.group(1).strip() if m else ""
    html = re.sub(r"<aside>.*?</aside>", "", raw, flags=re.S).strip()
    for blob, name in BLOBS.items():
        if blob in html:
            shutil.copy(ROOT / "labs" / "out" / name, IMG / name)
            html = html.replace(f"/_blob/{blob}", f"img/{name}")
    assert "/_blob/" not in html, sid
    title = re.sub(r"<[^>]+>", "", (re.search(r"<h[12][^>]*>(.*?)</h[12]>", html, flags=re.S) or [None, sid])[1])
    part = starts.get(sid, part)
    timing = re.match(r"(\d+:\d\d)[–-](\d+:\d\d)\.\s*", notes)
    slides.append({"id": sid, "title": title.strip(), "part": part, "html": html,
                   "time": f"{timing.group(1)}–{timing.group(2)}" if timing else "",
                   "notes": notes[timing.end():] if timing else notes})
css = re.sub(r"(?m)^body\s*\{", ":host {", (DECK / "deck.css").read_text(encoding="utf-8"))
css += ("\nsection{width:1920px;height:1080px;overflow:hidden;transform-origin:0 0;transform:scale(var(--k,.3))}"
        "\n.fragment{opacity:1}\n")
fonts = [f["href"] for f in deck["faces"].values()]
(CONTENT / "slides.json").write_text(json.dumps({"title": deck["title"], "css": css, "fonts": fonts, "slides": slides},
                                                ensure_ascii=False), encoding="utf-8")

# ---- lessons ----------------------------------------------------------------
md = markdown.Markdown(extensions=["fenced_code", "tables", "sane_lists"])
lessons = []
for p in sorted((ROOT / "docs").glob("lesson-*.md")):
    text = p.read_text(encoding="utf-8")
    n = int(re.search(r"lesson-(\d)", p.name).group(1))
    title = re.match(r"#\s*(.+)", text).group(1).strip()
    maths = []  # keep $...$ and $$...$$ away from Markdown (underscores would become italics)

    def stash(m):
        maths.append(m.group(0))
        return f"MATHSTASH{len(maths) - 1}X"
    src = re.sub(r"\$\$.+?\$\$|\$[^$\n]+\$", stash, text.split("\n", 1)[1])
    body = md.reset().convert(src)
    body = re.sub(r"MATHSTASH(\d+)X", lambda m: maths[int(m.group(1))].replace("&", "&amp;")
                  .replace("<", "&lt;").replace(">", "&gt;"), body)
    body = re.sub(r"(<code>python labs/(lab(\d)_\w+)\.py</code>)",
                  r'<a href="#lab-\3">\1</a>', body)
    lessons.append({"n": n, "title": re.sub(r"^Lesson \d+\s*[—-]\s*", "", title), "html": body})
(CONTENT / "notes.json").write_text(json.dumps(lessons, ensure_ascii=False), encoding="utf-8")

# ---- labs -------------------------------------------------------------------
readme = (ROOT / "labs" / "README.md").read_text(encoding="utf-8")
rows = {}
for line in readme.splitlines():
    m = re.match(r"\|\s*\[`(lab(\d)_\w+\.py)`\]\([^)]*\)\s*\|(.*?)\|(.*?)\|(.*?)\|", line)
    if m:
        rows[int(m.group(2))] = [m.group(1), m.group(3).strip(), m.group(4).strip(), m.group(5).strip()]
ex = {}
for m in re.finditer(r"\*\*Lab (\d)\*\*\n((?:- .*\n(?:  .*\n)*)+)", readme):
    items = re.split(r"\n- ", "\n" + m.group(2).strip())[1:]
    ex[int(m.group(1))] = [md.reset().convert(" ".join(x.split())) for x in items]
sec = lambda name: readme.split(f"## {name}", 1)[1].split("\n## ", 1)[0].strip()
labs = []
for n in range(1, 7):
    f, lesson, exps, head = rows[n]
    out_txt = (REC / f"lab{n}.txt").read_text(encoding="utf-8").replace("labs\\out\\", "labs/out/")
    images = list(dict.fromkeys(re.findall(r"-> wrote labs/out/(\S+\.png)", out_txt)))
    for name in images:
        shutil.copy(ROOT / "labs" / "out" / name, IMG / name)
    inl = lambda s: re.sub(r"^<p>(.*)</p>$", lambda m: m.group(1), md.reset().convert(s), flags=re.S)
    labs.append({"n": n, "file": f, "lesson": lesson.replace("&", "&amp;").replace("<", "&lt;"), "experiments": inl(exps), "headline": inl(head),
                 "source": (ROOT / "labs" / f).read_text(encoding="utf-8"), "output": out_txt,
                 "images": images, "exercises": ex.get(n, [])})
info = {"intro": md.reset().convert(readme.split("\n", 1)[1].split("```", 1)[0].strip()),
        "how": md.reset().convert(sec("How to work through a lab (students)")),
        "why": md.reset().convert(sec("Why NumPy maps onto CUDA")),
        "grading": md.reset().convert(sec("Grading suggestion")),
        "rtlab": (ROOT / "labs" / "rtlab.py").read_text(encoding="utf-8"), "labs": labs}
(CONTENT / "labs.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")

for p in sorted(CONTENT.iterdir()):
    print(f"{p.name:12s} {p.stat().st_size:>8,d} bytes")
print("images:", len(list(IMG.iterdir())))
