"""강의 자료를 GitHub Pages용 정적 사이트로 만드는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install -r tools/requirements-site.txt
    python tools/build_site.py            # docs/ 에 사이트를 만든다
    python tools/build_site.py --serve    # 만든 뒤 http://127.0.0.1:8000 에서 미리 보기

하는 일
1. README.md, 용어 사전, 집필 가이드, 그림을 build/site_src/ 로 복사합니다.
2. 복사하면서 마크다운을 사이트 생성기(MkDocs)의 표기로 바꿉니다.
   - 수식: ```math 블록 → $$…$$, 문장 속 $`…`$ → $…$ (KaTeX로 그림)
   - <details> → <details markdown="1"> (접힌 답 안의 마크다운과 수식도 보이게)
   - 사이트에 없는 파일(.py 등)로 가는 링크 → GitHub의 파일 주소
3. 목차(nav)를 막·장 순서로 만들고 MkDocs로 docs/ 에 빌드합니다.

GitHub 설정의 Pages에서 이 브랜치의 /docs 폴더를 고르면 사이트가 열립니다.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "build" / "site_src"
OUT = ROOT / "docs"
REPO = "MinBang/RL-STUDY"
SITE_URL = "https://minbang.github.io/RL-STUDY/"
TOP_FILES = {"README.md": "README.md", "GLOSSARY.md": "GLOSSARY.md", "STYLE_GUIDE.md": "STYLE_GUIDE.md"}
CONTENT_DIRS = ["images", "act1-foundations", "act2-episodic-control"]   # images: 첫 화면(README.md)의 그림
ASSET_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".wav", ".mp3"}


def git_ref():
    try:
        return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "main"


# ---------------------------------------------------------------------------- 마크다운 변환
MATH_BLOCK = re.compile(r"^(?P<indent>[ \t]*)```math[ \t]*\n(?P<body>.*?)\n(?P=indent)```[ \t]*$", re.S | re.M)
INLINE_MATH = re.compile(r"\$`(.+?)`\$")
LINK = re.compile(r"(\]\()([^)\s]+)(\))")


# 장 README 끝의 부가 정보. 사이트에서는 구분선 아래에 절마다 접어 두어, 본문만 먼저 보이게 한다.
APPENDIX = ("핵심 논문과 자료", "실습 노트북", "그림", "새로 나오는 용어")
CHAPTER_README = re.compile(r"^act\d-[^/]+/(part[^/]+/)?ch[^/]+/README\.md$")


def fold_appendix(text):
    parts = re.split(r"(?m)^(?=## )", text)
    names = [p.splitlines()[0][3:].strip() if p.startswith("## ") else None for p in parts]
    first = next((i for i, n in enumerate(names) if n in APPENDIX), None)
    if first is None:
        return text
    if not all(n in APPENDIX for n in names[first:]):
        raise SystemExit(f"부가 정보({', '.join(APPENDIX)}) 뒤에 다른 절이 있습니다: {names[first:]}")
    out = "".join(parts[:first]).rstrip("\n") + "\n\n---\n\n"
    for p in parts[first:]:
        title, _, body = p.partition("\n")
        out += (f'<details class="appendix" markdown="1">\n<summary>{title[3:].strip()}</summary>\n\n'
                f"{body.strip()}\n\n</details>\n\n")
    return out


def convert_markdown(text, rel_path, ref):
    """GitHub용 README 표기를 MkDocs(arithmatex + KaTeX) 표기로 바꾼다."""
    text = MATH_BLOCK.sub(lambda m: f"{m['indent']}$$\n{m['body']}\n{m['indent']}$$", text)
    text = INLINE_MATH.sub(lambda m: "$" + m.group(1) + "$", text)
    text = re.sub(r"<details>", '<details markdown="1">', text)
    # 장과 막 첫머리의 '위치 / 이전 · 다음' 상자는 GitHub에서 길을 찾는 데만 쓴다. 사이트에는 메뉴와 아래쪽 이전·다음 단추가 있다
    text = re.sub(r"(?m)^> \*\*위치\*\*:.*\n(?:>.*\n)*\n?", "", text, count=1)
    if CHAPTER_README.match(rel_path.as_posix()):
        text = fold_appendix(text)

    here = rel_path.parent

    def fix_link(m):
        target = m.group(2)
        if re.match(r"^(https?:|mailto:|#)", target):
            return m.group(0)
        path, _, anchor = target.partition("#")
        resolved = (ROOT / here / path).resolve()
        try:
            rel = resolved.relative_to(ROOT)
        except ValueError:
            return m.group(0)
        if resolved.suffix in {".md", ".ipynb"} or resolved.suffix.lower() in ASSET_SUFFIXES:
            return m.group(0)                                         # 사이트 안에 있는 페이지와 그림
        if resolved.is_dir():
            if (resolved / "README.md").exists():
                return m.group(1) + path.rstrip("/") + "/README.md" + ("#" + anchor if anchor else "") + m.group(3)
            kind = "tree"
        else:
            kind = "blob"
        url = f"https://github.com/{REPO}/{kind}/{ref}/{rel.as_posix()}" + ("#" + anchor if anchor else "")
        return m.group(1) + url + m.group(3)

    return LINK.sub(fix_link, text)


# ---------------------------------------------------------------------------- 복사
def copy_tree(ref):
    if SRC.exists():
        shutil.rmtree(SRC)
    SRC.mkdir(parents=True)
    for name in TOP_FILES:
        rel = Path(name)
        (SRC / rel).write_text(convert_markdown((ROOT / rel).read_text(encoding="utf-8"), rel, ref), encoding="utf-8")
    for d in CONTENT_DIRS:
        for f in sorted((ROOT / d).rglob("*")):
            if f.is_dir() or ".ipynb_checkpoints" in f.parts or "__pycache__" in f.parts:
                continue
            rel = f.relative_to(ROOT)
            dest = SRC / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if f.suffix == ".md":
                dest.write_text(convert_markdown(f.read_text(encoding="utf-8"), rel, ref), encoding="utf-8")
            elif f.suffix == ".ipynb" or f.suffix.lower() in ASSET_SUFFIXES:
                shutil.copy2(f, dest)
    (SRC / "assets").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "tools" / "site" / "extra.css", SRC / "assets" / "extra.css")
    shutil.copy2(ROOT / "tools" / "site" / "katex-init.js", SRC / "assets" / "katex-init.js")
    for js in ("nav-toggle.js", "highlight.js", "print.js"):   # 메뉴·목차 접기, 형광펜, 인쇄할 때 답 펼치기
        shutil.copy2(ROOT / "tools" / "site" / js, SRC / "assets" / js)
    shutil.copytree(ROOT / "tools" / "site" / "katex", SRC / "assets" / "katex")   # KaTeX 0.16(MIT)를 사이트 안에 함께 둔다


# ---------------------------------------------------------------------------- 목차
def md_title(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.parent.name


def short_title(path):
    """'2.12 그림을 그리는 트랜스포머 — 확산 모델과 DiT' → 그대로, 막 README는 앞부분만."""
    return md_title(path)


def nb_title(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    first = "".join(nb["cells"][0]["source"]) if nb["cells"] else ""
    m = re.search(r"^##\s+(.+)$", first, re.M)
    sub = m.group(1).strip() if m else path.stem
    num = path.name.split("_")[0]
    return f"실습 {num} · {sub}"


def chapter_entry(ch_dir):
    """장 하나: 장 제목을 누르면 README(설명), 그 아래에 실습 노트북들."""
    rel = ch_dir.relative_to(ROOT)
    items = [(rel / "README.md").as_posix()]
    for nb in sorted(ch_dir.glob("*.ipynb")):
        items.append({nb_title(nb): (rel / nb.name).as_posix()})
    return {md_title(ch_dir / "README.md"): items}


def build_nav():
    nav = [{"처음": "README.md"}]
    for act, label in (("act1-foundations", "1막 · 강화학습의 기초"), ("act2-episodic-control", "2막 · 에피소드 기억")):
        d = ROOT / act
        nav.append({label: [f"{act}/README.md"] + [chapter_entry(c) for c in sorted(d.glob("ch*")) if (c / "README.md").exists()]})
    nav.append({"부록": [{"용어 사전": "GLOSSARY.md"}, {"집필 가이드": "STYLE_GUIDE.md"}]})
    return nav


# ---------------------------------------------------------------------------- 설정과 빌드
def write_config(ref):
    config = {
        "site_name": "강화학습 첫걸음",
        "site_description": "보상에서 기억까지 — 그림과 코드로 배우는 강화학습 강의",
        "site_url": SITE_URL,
        "repo_url": f"https://github.com/{REPO}",
        "repo_name": REPO,
        "edit_uri": f"blob/{ref}/",
        "docs_dir": str(SRC),
        "site_dir": str(OUT),
        "use_directory_urls": True,
        "theme": {
            "name": "material", "language": "ko",
            "font": {"text": "Noto Sans KR", "code": "JetBrains Mono"},
            "palette": [
                {"media": "(prefers-color-scheme: light)", "scheme": "default", "primary": "deep purple", "accent": "deep orange",
                 "toggle": {"icon": "material/weather-night", "name": "어두운 화면으로"}},
                {"media": "(prefers-color-scheme: dark)", "scheme": "slate", "primary": "deep purple", "accent": "deep orange",
                 "toggle": {"icon": "material/weather-sunny", "name": "밝은 화면으로"}},
            ],
            "features": ["navigation.tabs", "navigation.sections", "navigation.indexes", "navigation.top",
                         "navigation.footer", "navigation.tracking", "toc.follow", "search.suggest", "search.highlight",
                         "content.code.copy"],
            "icon": {"repo": "fontawesome/brands/github"},
        },
        "markdown_extensions": [
            "tables", "admonition", "attr_list", "md_in_html", "footnotes",
            {"toc": {"permalink": True, "slugify": "@@SLUGIFY@@"}},
            {"pymdownx.arithmatex": {"generic": True}},
            {"pymdownx.highlight": {"anchor_linenums": True}},
            "pymdownx.inlinehilite",
            {"pymdownx.superfences": {"custom_fences": [
                {"name": "mermaid", "class": "mermaid", "format": "!!python/name:pymdownx.superfences.fence_code_format"}]}},
            "pymdownx.details", "pymdownx.tilde",
        ],
        "plugins": [
            {"search": {"separator": r'[\s\-,:!=\[\]()"/]+|(?!\b)(?=[A-Z][a-z])'}},
            {"mkdocs-jupyter": {"include": ["*.ipynb"], "execute": False, "include_source": False,
                                "ignore_h1_titles": True, "remove_tag_config": {}}},
        ],
        "extra_javascript": ["assets/katex/katex.min.js", "assets/katex/contrib/auto-render.min.js", "assets/katex-init.js",
                             "assets/nav-toggle.js",
                             "assets/highlight.js", "assets/print.js"],
        "extra_css": ["assets/katex/katex.min.css", "assets/extra.css"],
        "nav": build_nav(),
        "validation": {"omitted_files": "info", "absolute_links": "info", "unrecognized_links": "info"},
    }
    path = ROOT / "build" / "mkdocs.yml"
    text = json.dumps(config, ensure_ascii=False, indent=1)
    # mermaid 형식 함수는 YAML 태그로 넣어야 하므로 문자열을 풀어 준다
    text = text.replace('"!!python/name:pymdownx.superfences.fence_code_format"', "!!python/name:pymdownx.superfences.fence_code_format")
    # 한글 제목의 앵커를 GitHub처럼(글자를 지우지 않고) 만든다
    text = text.replace('"@@SLUGIFY@@"', '!!python/object/apply:pymdownx.slugs.slugify {kwds: {case: lower}}')
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------- 빌드 뒤 손질
STYLE = re.compile(r"<style[^>]*>.*?</style>", re.S)


HREF = re.compile(r'(<a [^>]*?href=")([^"]+)(")')


def fix_notebook_links(html, page, nb_dir, ref):
    """노트북 안의 상대 링크(README.md, 다른 노트북, .py)를 사이트 주소로 바꾼다."""
    import os
    head, sep, body = html.partition('<article class="md-content__inner md-typeset">')
    if not sep:
        return html

    def fix(m):
        href = m.group(2)
        if re.match(r"^(https?:|mailto:|#|data:|javascript:)", href):
            return m.group(0)
        path, _, anchor = href.partition("#")
        src = (ROOT / nb_dir / path).resolve()
        try:
            rel = src.relative_to(ROOT)
        except ValueError:
            return m.group(0)
        if src.suffix == ".md":
            site = rel.parent if src.name == "README.md" else rel.with_suffix("")
        elif src.suffix == ".ipynb":
            site = rel.with_suffix("")
        elif src.is_dir() and (src / "README.md").exists():
            site = rel
        elif src.suffix.lower() in ASSET_SUFFIXES:
            site = None
            url = os.path.relpath(OUT / rel, page.parent)
            return m.group(1) + url + m.group(3)
        else:
            kind = "tree" if src.is_dir() else "blob"
            return m.group(1) + f"https://github.com/{REPO}/{kind}/{ref}/{rel.as_posix()}" + ("#" + anchor if anchor else "") + m.group(3)
        url = os.path.relpath(OUT / site, page.parent).replace(os.sep, "/") + "/"
        if url == "./":
            url = "./"
        return m.group(1) + url + ("#" + anchor if anchor else "") + m.group(3)

    return head + sep + HREF.sub(fix, body)


def postprocess(ref):
    """노트북 페이지마다 반복되는 큰 스타일을 공통 CSS 파일 하나로 빼고, 노트북 페이지 위에 링크 줄을 붙인다."""
    import hashlib
    saved = {}
    notebooks = {p.relative_to(ROOT).with_suffix("").as_posix(): p.relative_to(ROOT).as_posix()
                 for d in CONTENT_DIRS for p in (ROOT / d).rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts}
    for page in OUT.rglob("index.html"):
        rel_dir = page.parent.relative_to(OUT).as_posix()
        if rel_dir not in notebooks:
            continue
        html = page.read_text(encoding="utf-8")
        depth = len(page.parent.relative_to(OUT).parts)
        prefix = "../" * depth

        def swap(m):
            block = m.group(0)
            if len(block) < 20000:
                return block
            h = hashlib.sha1(block.encode()).hexdigest()[:10]
            if h not in saved:
                css = re.sub(r"^<style[^>]*>|</style>$", "", block)
                (OUT / "assets" / f"nb-{h}.css").write_text(css, encoding="utf-8")
                saved[h] = True
            return f'<link rel="stylesheet" href="{prefix}assets/nb-{h}.css">'

        html = STYLE.sub(swap, html)
        # 노트북 페이지의 MathJax 불러오기를 빼고, 다른 페이지처럼 KaTeX(assets/katex)로 수식을 그린다
        html = re.sub(r"<script data-mkdocs-jupyter-mathjax=.*?</script>", "", html, flags=re.S)
        path = notebooks[rel_dir]
        html = fix_notebook_links(html, page, Path(path).parent, ref)
        bar = (f'<p class="nb-links">'
               f'<a href="https://colab.research.google.com/github/{REPO}/blob/{ref}/{path}">Colab에서 열기</a> · '
               f'<a href="https://github.com/{REPO}/blob/{ref}/{path}">GitHub에서 보기</a> · '
               f'<a href="https://raw.githubusercontent.com/{REPO}/{ref}/{path}" download>노트북 내려받기(.ipynb)</a>'
               f'</p>')
        html = html.replace('<article class="md-content__inner md-typeset">', '<article class="md-content__inner md-typeset">' + bar, 1)
        page.write_text(html, encoding="utf-8")
    return len(saved)


PDF_ICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 '
            '2-2V8l-6-6m4 18H6V4h7v5h5v11m-6-1-4-4h2.5v-3h3v3H16l-4 4z"/></svg>')


def add_pdfs():
    """pdf/(tools/build_pdf.py가 만든 PDF)를 사이트에 넣고, 장과 막 페이지 제목 옆에 'PDF' 내려받기 버튼을 단다."""
    src = ROOT / "pdf"
    manifest = src / "manifest.json"
    if not manifest.exists():
        return 0
    (OUT / "pdf").mkdir(exist_ok=True)
    for f in src.glob("*.pdf"):
        shutil.copy2(f, OUT / "pdf" / f.name)
    n = 0
    for rel_dir, info in json.loads(manifest.read_text(encoding="utf-8")).items():
        page = OUT / rel_dir / "index.html"
        if not page.exists() or not (src / info["file"]).exists():
            continue
        prefix = "../" * len(Path(rel_dir).parts)
        size = (src / info["file"]).stat().st_size / 1e6
        title = f'{info["label"]} ({size:.1f}MB)'
        button = (f'<a href="{prefix}pdf/{info["file"]}" download="{info["download"]}" class="md-content__button md-icon pdf-download" '
                  f'title="{title}" aria-label="{title}">{PDF_ICON}<span>PDF</span></a>')
        html = page.read_text(encoding="utf-8")
        html = html.replace('<article class="md-content__inner md-typeset">',
                            '<article class="md-content__inner md-typeset">' + button, 1)
        page.write_text(html, encoding="utf-8")
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true")
    args = ap.parse_args()
    ref = git_ref()
    copy_tree(ref)
    config = write_config(ref)
    if OUT.exists():
        shutil.rmtree(OUT)
    subprocess.run([sys.executable, "-m", "mkdocs", "build", "-f", str(config), "--quiet"], check=True)
    n_css = postprocess(ref)
    n_pdf = add_pdfs()
    (OUT / ".nojekyll").write_text("")
    print(f"노트북 공통 스타일 {n_css}개를 assets/ 로 뺐습니다.")
    print(f"PDF 내려받기 버튼을 {n_pdf}개 페이지에 달았습니다." if n_pdf else "pdf/가 없어 PDF 버튼은 달지 않았습니다(tools/build_pdf.py).")
    print(f"사이트를 만들었습니다: {OUT}")
    if args.serve:
        subprocess.run([sys.executable, "-m", "http.server", "8000", "-d", str(OUT)])


if __name__ == "__main__":
    main()
