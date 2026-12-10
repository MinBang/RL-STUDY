"""장마다, 막마다, 그리고 강의 전체를 한 권으로 묶은 PDF를 만듭니다.

만들어 둔 웹사이트(docs/)의 각 페이지를 브라우저(Playwright의 Chromium)로 열어 A4로 인쇄하고,
막마다(그리고 통합본은 강의 전체를) 표지, 저자와 이 자료에 대한 소개, 쪽 번호가 붙은 차례, 책갈피를 붙여
한 파일로 합칩니다. 결과는 저장소의 pdf/ 폴더에 두고, build_site.py가 사이트를 만들 때 docs/pdf/로 옮기며
각 페이지 제목 옆에 'PDF' 내려받기 버튼을 붙입니다.

순서(저장소 최상위 폴더에서):
    python tools/build_site.py      # 1. 사이트를 만든다
    python tools/build_pdf.py       # 2. 사이트에서 PDF를 만든다(1~2분)
    python tools/build_site.py      # 3. PDF와 내려받기 버튼을 넣어 사이트를 다시 만든다

필요한 것: Node.js와 playwright(npm), pypdf, Pillow, koreanize-matplotlib(나눔고딕).
나눔고딕과 표지의 나눔명조(OFL)는 처음 한 번 Google Fonts 저장소에서 build/fonts/로 내려받습니다.
그림은 PDF 크기를 줄이려고 JPEG로 바꿔 넣습니다. 내용이 같으면 몇 번을 만들어도 같은 파일이 나옵니다.
"""
import argparse
import datetime
import functools
import hashlib
import html
import http.server
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, ByteStringObject

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdf_front  # noqa: E402  표지, 저자 소개, 차례

ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = ROOT / "docs"
PDF_DIR = ROOT / "pdf"
CACHE = ROOT / "build" / "pdf_images"
FONT_CACHE = ROOT / "build" / "fonts"
SITE_URL = pdf_front.SITE_URL
BOOK = pdf_front.BOOK
MAX_WIDTH = 1300          # PDF에 넣는 그림의 최대 가로 픽셀(A4 본문 폭에서 180dpi 남짓)
JPEG_QUALITY = 78
KR_FONTS = Path(__import__("koreanize_matplotlib").__file__).parent / "fonts"   # 나눔고딕(그림과 같은 글꼴)
GOOGLE_FONTS = "https://raw.githubusercontent.com/google/fonts/main/ofl/{}/{}"
FULL_FILE = "RL-STUDY-full.pdf"


def fonts():
    """PDF에 넣을 고정 글꼴. 나눔고딕·나눔명조(OFL)는 Google Fonts 저장소의 파일을 build/fonts/에 받아 둔다.
    (koreanize-matplotlib에 든 나눔고딕 보통·굵게 파일은 브라우저의 글꼴 검사를 통과하지 못해 쓰지 않는다.)"""
    f = {"NanumGothicLight.ttf": str(KR_FONTS / "NanumGothicLight.ttf")}
    f.update({n: f"/usr/share/fonts/truetype/dejavu/{n}" for n in ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf")})
    FONT_CACHE.mkdir(parents=True, exist_ok=True)
    for family, names in (("nanumgothic", ("NanumGothic-Regular.ttf", "NanumGothic-Bold.ttf")),
                          ("nanummyeongjo", ("NanumMyeongjo-Regular.ttf", "NanumMyeongjo-Bold.ttf", "NanumMyeongjo-ExtraBold.ttf"))):
        for n in names:
            path = FONT_CACHE / n
            if not path.exists():
                urllib.request.urlretrieve(GOOGLE_FONTS.format(family, n), path)
            f[n] = str(path)
    return f


def md_title(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.parent.name


def acts():
    """막마다 (폴더, 막 제목, [(README 경로, 종류)]). 종류: 'act'(막 소개), 'ch'(장)."""
    out = []
    for d in sorted(ROOT.glob("act*")):
        if not (d / "README.md").exists():
            continue
        items = [(d / "README.md", "act")] + [(c / "README.md", "ch") for c in sorted(d.glob("ch*")) if (c / "README.md").exists()]
        out.append((d.name, md_title(d / "README.md"), items))
    return out


def chapter_file(readme):
    """'1.3 멀리 보는 계산 …' 장의 README → '1.3-return-and-value.pdf'."""
    num = md_title(readme).split()[0]
    slug = re.sub(r"^ch\d+-", "", readme.parent.name)
    return f"{num}-{slug}.pdf"


def last_change(*paths):
    """주어진 파일·폴더를 마지막으로 고친 커밋의 날짜. PDF의 날짜를 이것으로 정해, 내용이 같으면 같은 파일이 나오게 한다."""
    out = subprocess.run(["git", "log", "-1", "--format=%cs", "--", *map(str, paths)], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip() or datetime.date.today().isoformat()


def finish(writer, title, date, dest):
    """메타데이터와 문서 ID를 내용에서만 정해(인쇄한 시각을 지워) 쓴다."""
    stamp = "D:" + date.replace("-", "") + "000000Z"
    writer.add_metadata({"/Title": title, "/Author": pdf_front.AUTHOR, "/Subject": "CC BY 4.0", "/Creator": BOOK,
                         "/Producer": "tools/build_pdf.py", "/CreationDate": stamp, "/ModDate": stamp})
    ident = ByteStringObject(hashlib.md5(f"{title}|{date}".encode()).digest())
    writer._ID = ArrayObject([ident, ident])
    with open(dest, "wb") as fh:
        writer.write(fh)


def shrink_images():
    """docs/의 그림을 PDF용 JPEG로 줄여 build/pdf_images/에 같은 경로로 둔다(바뀐 그림만 다시 만든다)."""
    n = 0
    params = f"{MAX_WIDTH} {JPEG_QUALITY}"
    stamp = CACHE / ".params"
    if CACHE.exists() and (not stamp.exists() or stamp.read_text() != params):
        shutil.rmtree(CACHE)            # 줄이는 설정이 바뀌면 처음부터 다시 만든다
    CACHE.mkdir(parents=True, exist_ok=True)
    stamp.write_text(params)
    for src in list(SITE_DIR.rglob("*.png")) + list(SITE_DIR.rglob("*.jpg")):
        rel = src.relative_to(SITE_DIR)
        if rel.parts[0] == "assets":
            continue
        dst = CACHE / rel
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        im = Image.open(src)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, "white")
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        if im.width > MAX_WIDTH:
            im = im.resize((MAX_WIDTH, round(im.height * MAX_WIDTH / im.width)), Image.LANCZOS)
        im.save(dst, "JPEG", quality=JPEG_QUALITY, optimize=True)
        n += 1
    return n


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve(directory):
    handler = functools.partial(QuietHandler, directory=str(directory))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/"


class Renderer:
    """pdf_render.cjs로 여러 페이지를 한 번에 인쇄한다."""

    def __init__(self, node, base, tmp, font_files):
        self.node, self.base, self.tmp, self.fonts = node, base, tmp, font_files
        self.calls = 0

    def run(self, jobs):
        self.calls += 1
        job_file = self.tmp / f"jobs{self.calls}.json"
        job_file.write_text(json.dumps({"base": self.base, "site": SITE_URL, "cacheDir": str(CACHE), "fonts": self.fonts,
                                        "jobs": jobs}, ensure_ascii=False), encoding="utf-8")
        subprocess.run([self.node, str(ROOT / "tools" / "pdf_render.cjs"), str(job_file)], check=True)


def pages(path):
    return len(PdfReader(str(path)).pages)


def squash(text):
    """제목을 견주기 위해 빈칸과 ¶를 지운다(웹 페이지의 제목과 PDF에서 뽑은 줄을 같은 꼴로)."""
    return re.sub(r"[\s¶]", "", text)


def h2_titles(rel_dir):
    """웹 페이지 본문의 절 제목(h2)."""
    page = SITE_DIR / rel_dir / "index.html" if rel_dir else SITE_DIR / "index.html"
    t = page.read_text(encoding="utf-8")
    art = t[t.find("<article"):t.find("</article>")]
    return [squash(html.unescape(re.sub(r"<[^>]+>|&para;", "", m))) for m in re.findall(r"<h2[^>]*>(.*?)</h2>", art, re.S)]


def low_headings(pdf, titles, limit=0.8):
    """PDF에서 쪽 아래 20%(본문 영역 기준) 안에서 시작하는 절 제목을, 문서에 나오는 차례대로 찾는다."""
    out = subprocess.run(["pdftotext", "-bbox-layout", str(pdf), "-"], capture_output=True, text=True).stdout
    found = []
    for pg in re.finditer(r'<page width="[\d.]+" height="([\d.]+)">(.*?)</page>', out, re.S):
        height = float(pg.group(1))
        top, bottom = height * 16 / 297, height * (297 - 16) / 297          # 위·아래 여백 16mm
        line_limit = top + limit * (bottom - top)
        for ln in re.finditer(r'<line xMin="[\d.]+" yMin="([\d.]+)"[^>]*>(.*?)</line>', pg.group(2), re.S):
            if float(ln.group(1)) < line_limit:
                continue
            text = squash(html.unescape("".join(re.findall(r">([^<]*)</word>", ln.group(2)))))
            for t in titles:
                if len(text) >= 4 and t.startswith(text) and t not in found:
                    found.append(t)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", default="node")
    args = ap.parse_args()
    if not (SITE_DIR / "index.html").exists():
        raise SystemExit("docs/가 없습니다. 먼저 python tools/build_site.py 를 실행하세요.")
    print(f"PDF용 그림 {shrink_images()}장을 줄였습니다.")
    httpd, base = serve(SITE_DIR)
    tmp = Path(tempfile.mkdtemp(prefix="pdf-"))
    render = Renderer(args.node, base, tmp, fonts())
    if PDF_DIR.exists():
        shutil.rmtree(PDF_DIR)
    PDF_DIR.mkdir()

    # 1) 본문 페이지: 장마다 PDF로(장은 pdf/에 그대로 남기고, 막·부 소개와 첫 화면, 부록은 합칠 때만 쓴다)
    jobs, manifest, books = [], {}, []
    def content(rel_dir, title, out):
        jobs.append({"url": base + (rel_dir + "/" if rel_dir else ""), "out": str(out), "footer": f"{BOOK} · {title}",
                     "rel": rel_dir, "breakBefore": []})
        return out
    front = content("", "강의 소개", tmp / "front.pdf")
    glossary = content("GLOSSARY", "용어 사전", tmp / "glossary.pdf")
    for act_dir, act_title, items in acts():
        parts = []
        for readme, kind in items:
            rel_dir = readme.parent.relative_to(ROOT).as_posix()
            title = md_title(readme)
            if kind in ("ch", "pch"):
                out = content(rel_dir, title, PDF_DIR / chapter_file(readme))
                manifest[rel_dir] = {"file": out.name, "download": f"RL-STUDY_{out.name}",   # 한글 파일 이름은 일부 브라우저가 버린다
                                     "label": "이 장을 PDF로 내려받기"}
            else:
                out = content(rel_dir, title, tmp / f"{rel_dir.replace('/', '_')}.pdf")
            parts.append({"title": "막 소개" if kind == "act" else title, "full_title": title, "file": out,
                          "sub": kind == "pch", "date": last_change(readme.parent)})
        books.append({"dir": act_dir, "title": act_title, "parts": parts, "date": last_change(ROOT / act_dir)})
    print(f"페이지 {len(jobs)}개를 PDF로 인쇄합니다", end="", flush=True)
    render.run(jobs)
    # 장은 늘 새 쪽에서 시작한다(장마다 따로 인쇄하므로). 절은 이어서 흐르게 두되, 절 제목이 쪽 아래 20% 안에서
    # 시작하면 그 절만 새 쪽으로 넘긴다. 앞 절을 넘기면 뒤가 밀리므로 더 찾을 것이 없을 때까지 되풀이한다.
    # 앞 절을 넘기면 뒤의 절들이 모두 밀리므로, 한 번에 하나씩(문서에서 가장 앞에 있는 것부터) 넘기고 다시 인쇄해 확인한다.
    titles = {j["out"]: h2_titles(j["rel"]) for j in jobs}
    todo = list(jobs)
    for round_ in range(40):
        redo = []
        for j in todo:
            low = [t for t in low_headings(j["out"], titles[j["out"]]) if t not in j["breakBefore"]]
            if low:
                j["breakBefore"].append(low[0])
                redo.append(j)
        if not redo:
            break
        print(f"{round_ + 1}회: 절 {len(redo)}개를 새 쪽으로 넘겨 다시 인쇄합니다", end="", flush=True)
        render.run(redo)
        todo = redo
    print(f"새 쪽에서 시작하게 된 절: 모두 {sum(len(j['breakBefore']) for j in jobs)}개")
    for b in books:                                    # 장 PDF마다 날짜와 ID를 내용에 맞게 정리
        for p in b["parts"]:
            if p["file"].parent == PDF_DIR:
                finish(PdfWriter(clone_from=str(p["file"])), f"{BOOK} — {p['full_title']}", p["date"], p["file"])

    # 2) 책 만들기: 막마다 한 권, 그리고 통합본
    whole_date = last_change(ROOT / "README.md", ROOT / "GLOSSARY.md", *(ROOT / b["dir"] for b in books))
    volumes = []
    for b in books:
        sections = [(None, b["parts"])]
        volumes.append({"file": f"{b['dir']}.pdf", "title": f"{BOOK} — {b['title']}", "cover": b["title"].split(" — ")[0],
                        "date": b["date"], "sections": sections, "toc_title": "차례"})
        manifest[b["dir"]] = {"file": f"{b['dir']}.pdf", "download": f"RL-STUDY_{b['dir']}.pdf",
                              "label": "이 막 전체를 PDF로 내려받기"}
    full_sections = [("들어가며", [{"title": "강의 소개", "file": front, "sub": False}])]
    full_sections += [(b["title"], b["parts"]) for b in books]
    full_sections += [("부록", [{"title": "용어 사전", "file": glossary, "sub": False}])]
    volumes.append({"file": FULL_FILE, "title": f"{BOOK} — 통합본", "cover": "통합본 · 1막 기초부터 2막 MFEC까지",
                    "date": whole_date, "sections": full_sections, "toc_title": "차례"})
    manifest["."] = {"file": FULL_FILE, "download": f"RL-STUDY_{FULL_FILE.replace('RL-STUDY-', '')}",
                     "label": "강의 전체(통합본)를 PDF로 내려받기"}

    # 표지와 저자 소개(쪽 수가 정해져 있다)를 먼저 인쇄한다
    front_jobs = []
    for i, v in enumerate(volumes):
        v["cover_pdf"] = tmp / f"cover{i}.pdf"
        v["about_pdf"] = tmp / f"about{i}.pdf"
        front_jobs.append({"html": pdf_front.cover_html(v["cover"], v["date"]), "out": str(v["cover_pdf"])})
        front_jobs.append({"html": pdf_front.about_html(v["date"]), "out": str(v["about_pdf"])})
    render.run(front_jobs)

    # 차례: 쪽 번호는 차례 자신의 쪽 수에 따라 달라지므로, 쪽 수가 맞을 때까지(대개 한두 번) 다시 인쇄한다
    for v in volumes:
        v["toc_pages"] = 1
    for _ in range(3):
        toc_jobs = []
        for i, v in enumerate(volumes):
            page = pages(v["cover_pdf"]) + pages(v["about_pdf"]) + v["toc_pages"] + 1
            groups, v["layout"] = [], []
            for head, items in v["sections"]:
                rows, placed = [], []
                for it in items:
                    rows.append((it["title"], page, it.get("sub", False)))
                    placed.append((it, page))
                    page += pages(it["file"])
                groups.append((head, rows))
                v["layout"].append((head, placed))
            v["toc_pdf"] = tmp / f"toc{i}.pdf"
            toc_jobs.append({"html": pdf_front.toc_html(v["toc_title"], groups), "out": str(v["toc_pdf"])})
        render.run(toc_jobs)
        changed = False
        for v in volumes:
            n = pages(v["toc_pdf"])
            if n != v["toc_pages"]:
                v["toc_pages"], changed = n, True
        if not changed:
            break
    httpd.shutdown()

    for v in volumes:
        w = PdfWriter()
        for f in (v["cover_pdf"], v["about_pdf"], v["toc_pdf"]):
            w.append(str(f), import_outline=False)
        for _, placed in v["layout"]:                      # 쪽을 모두 붙인 다음에 책갈피를 단다
            for it, _ in placed:
                w.append(str(it["file"]), import_outline=False)
        w.add_outline_item("차례", pages(v["cover_pdf"]) + pages(v["about_pdf"]))
        for head, placed in v["layout"]:
            parent = w.add_outline_item(head, placed[0][1] - 1) if head else None
            for it, page in placed:
                w.add_outline_item(it["title"], page - 1, parent=parent)
        dest = PDF_DIR / v["file"]
        finish(w, v["title"], v["date"], dest)
        print(f"  {dest.name}: {pages(dest)}쪽, {dest.stat().st_size / 1e6:.1f}MB")
    (PDF_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    total = sum(p.stat().st_size for p in PDF_DIR.glob("*.pdf"))
    print(f"PDF {len(list(PDF_DIR.glob('*.pdf')))}개, 모두 {total / 1e6:.1f}MB를 만들었습니다: {PDF_DIR}")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
