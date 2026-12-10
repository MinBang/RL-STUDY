"""PDF 앞쪽(표지, 저자와 이 자료에 대하여, 차례)의 HTML. build_pdf.py가 쓴다.

표지 그림은 1막 내내 건너는 빙판길(FrozenLake 4×4)입니다. 강아지 보리가 구멍을 피해 출발 칸에서 목표까지
걸어간 발자국을 남기고, 둘레에는 강의에 나오는 기호(γ, π, ε, Q, G, max)가 흩어져 있습니다.
"""
import math
from html import escape

BOOK = "강화학습 첫걸음"
TAGLINE = "보상에서 기억까지"
AUTHOR = "민병준"
EMAIL = "okminkr@gmail.com"
SITE_URL = "https://minbang.github.io/RL-STUDY/"
REPO_URL = "https://github.com/MinBang/RL-STUDY"
SISTER_URL = "https://github.com/MinBang/LLM-STUDY"

INK, INK_2, DATA = "#191919", "#5a5a5a", "#6a4ce2"
PAPER = "#f6f1e6"
ICE, HOLE, GOAL = "#e3f0fb", "#2f3640", "#00b894"


# ------------------------------------------------------------------ 표지 그림
def _paw(x, y, angle, size=1.0, color=DATA, opacity=0.9):
    """발자국 하나: 큰 발바닥 하나와 발가락 넷. angle은 걸어가는 방향(도, 0 = 오른쪽)."""
    r = math.radians(angle)
    def pt(dx, dy):     # 발자국 좌표계(앞쪽 = +dx)를 그림 좌표로
        return x + (dx * math.cos(r) - dy * math.sin(r)) * size, y + (dx * math.sin(r) + dy * math.cos(r)) * size
    parts = []
    cx, cy = pt(-2, 0)
    parts.append(f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{6.2 * size:.1f}" ry="{5.2 * size:.1f}" '
                 f'transform="rotate({angle} {cx:.1f} {cy:.1f})"/>')
    for dx, dy in ((6.5, -6.5), (9, -2.2), (9, 2.2), (6.5, 6.5)):
        tx, ty = pt(dx, dy)
        parts.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="{2.3 * size:.1f}"/>')
    return f'<g fill="{color}" opacity="{opacity}">' + "".join(parts) + "</g>"


def lake_svg():
    """빙판길 4×4: 구멍 네 개, 출발 S, 목표 G. 보리의 발자국이 0→4→8→9→13→14→15 칸을 따라간다."""
    x0, y0, t, g = 232, 34, 92, 8
    holes = {5, 7, 11, 12}
    cells = []
    for i in range(16):
        r, c = divmod(i, 4)
        x, y = x0 + c * (t + g), y0 + r * (t + g)
        if i in holes:
            cells.append(f'<rect x="{x}" y="{y}" width="{t}" height="{t}" rx="12" fill="{ICE}"/>'
                         f'<ellipse cx="{x + t / 2}" cy="{y + t / 2 + 4}" rx="30" ry="22" fill="{HOLE}"/>'
                         f'<ellipse cx="{x + t / 2}" cy="{y + t / 2}" rx="30" ry="18" fill="#3d4654"/>')
        elif i == 15:
            cells.append(f'<rect x="{x}" y="{y}" width="{t}" height="{t}" rx="12" fill="{GOAL}"/>'
                         f'<text x="{x + t / 2}" y="{y + t / 2 + 14}" text-anchor="middle" font-family="PDFSerif, serif" '
                         f'font-size="40" font-weight="800" fill="white">G</text>')
        else:
            fill = "#ececec" if i == 0 else ICE
            cells.append(f'<rect x="{x}" y="{y}" width="{t}" height="{t}" rx="12" fill="{fill}"/>')
            # 얼음의 반짝임 두 줄
            cells.append(f'<path d="M{x + 16},{y + 26} l14,-10 M{x + 22},{y + 34} l8,-6" stroke="white" stroke-width="4" '
                         f'stroke-linecap="round" opacity="0.9"/>')
            if i == 0:
                cells.append(f'<text x="{x + t / 2}" y="{y + t / 2 + 14}" text-anchor="middle" font-family="PDFSerif, serif" '
                             f'font-size="40" font-weight="800" fill="#8a8a8a">S</text>')
    centers = {i: (x0 + (i % 4) * (t + g) + t / 2, y0 + (i // 4) * (t + g) + t / 2) for i in range(16)}
    path = [0, 4, 8, 9, 13, 14, 15]
    paws = []
    for a, b in zip(path, path[1:]):
        (xa, ya), (xb, yb) = centers[a], centers[b]
        ang = math.degrees(math.atan2(yb - ya, xb - xa))
        for k, frac in enumerate((0.3, 0.55, 0.8)):
            side = 7 if k % 2 == 0 else -7
            nx, ny = -math.sin(math.radians(ang)) * side, math.cos(math.radians(ang)) * side
            paws.append(_paw(xa + (xb - xa) * frac + nx, ya + (yb - ya) * frac + ny, ang, 0.95))
    symbols = [("γ", 60, 110, 40), ("π", 150, 64, 30), ("Q(s, a)", 30, 220, 24), ("ε", 168, 182, 28),
               ("G", 74, 312, 30), ("max", 140, 268, 22), ("r", 196, 360, 22), ("V", 40, 400, 26)]
    sym = "".join(f'<text x="{x}" y="{y}" font-size="{fs}" font-style="italic">{escape(tx)}</text>' for tx, x, y, fs in symbols)
    return f"""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 450" width="100%">
  <g font-family="PDFSerif, serif" fill="#a1968a" opacity="0.85">{sym}</g>
  <rect x="220" y="22" width="408" height="408" rx="20" fill="#f9fcff" stroke="#d7e6f4" stroke-width="2"/>
  {"".join(cells)}
  {"".join(paws)}
</svg>"""


def _page(body, extra_css=""):
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><style>
      @page {{ size: A4; margin: 0; }}
      html, body {{ margin: 0; padding: 0; }}
      body {{ font-family: 'PDFKR', sans-serif; color: {INK}; }}
      .sheet {{ width: 210mm; height: 297mm; box-sizing: border-box; position: relative; overflow: hidden; page-break-after: always; }}
      a {{ color: {DATA}; text-decoration: none; }}
      {extra_css}
    </style></head><body>{body}</body></html>"""


def cover_html(subtitle, edition):
    """표지: 위에 제목, 가운데 빙판길 그림, 아래에 웹사이트 주소와 판. subtitle은 막 이름이나 '통합본'."""
    css = f"""
      .cover {{ background: {PAPER}; padding: 30mm 22mm 0; }}
      .rule {{ height: 2.2mm; width: 34mm; background: {DATA}; margin-bottom: 9mm; }}
      .title {{ font-family: 'PDFSerif', serif; font-weight: 800; font-size: 38pt; line-height: 1.22; letter-spacing: -0.01em; margin: 0; }}
      .tag {{ font-family: 'PDFSerif', serif; font-size: 14pt; color: {INK_2}; margin: 6mm 0 0; }}
      .sub {{ display: inline-block; margin-top: 7mm; padding: 1.6mm 4mm; border: 0.5mm solid {DATA}; color: {DATA};
              font-size: 11.5pt; font-weight: 700; border-radius: 1mm; }}
      .art {{ position: absolute; left: 16mm; right: 16mm; top: 112mm; }}
      .foot {{ position: absolute; left: 22mm; right: 22mm; bottom: 20mm; display: flex; justify-content: space-between;
               align-items: flex-end; border-top: 0.35mm solid {INK}; padding-top: 4mm; }}
      .meta {{ font-size: 9pt; color: {INK_2}; line-height: 1.6; }}
    """
    body = f"""<div class="sheet cover">
      <div class="rule"></div>
      <h1 class="title">강화학습<br>첫걸음</h1>
      <p class="tag">{escape(TAGLINE)}</p>
      <div class="sub">{escape(subtitle)}</div>
      <div class="art">{lake_svg()}</div>
      <div class="foot"><div class="meta">{SITE_URL}</div><div class="meta">{edition} 판</div></div>
    </div>"""
    return _page(body, css)


def about_html(edition):
    """표지 다음 쪽: 저자 소개와 연락처, 이 자료의 취지와 라이선스, Claude로 만들었다는 것, 저장소 주소."""
    css = f"""
      .about {{ padding: 26mm 24mm; font-size: 10.2pt; line-height: 1.75; }}
      h2 {{ font-family: 'PDFSerif', serif; font-size: 15pt; margin: 0 0 4mm; padding-bottom: 2mm; border-bottom: 0.3mm solid #d9d2c5; }}
      section {{ margin-bottom: 11mm; }}
      .name {{ font-family: 'PDFSerif', serif; font-size: 13pt; font-weight: 700; margin: 0 0 2mm; }}
      p {{ margin: 0 0 2.6mm; }}
      table {{ border-collapse: collapse; font-size: 9.6pt; margin-top: 2mm; }}
      td {{ padding: 0.8mm 5mm 0.8mm 0; vertical-align: top; }}
      td:first-child {{ color: {INK_2}; white-space: nowrap; }}
      .cite {{ background: #f4f1ec; padding: 2.5mm 4mm; border-left: 1mm solid {DATA}; font-size: 9.4pt; margin: 3mm 0; }}
      .small {{ font-size: 9pt; color: {INK_2}; }}
    """
    body = f"""<div class="sheet about">
      <section>
        <h2>저자 소개</h2>
        <p class="name">{AUTHOR}</p>
        <p>세종대학교에서 박사과정을 마친 뒤, 한화시스템 사이버시큐리티팀에서 이상 탐지와 LLM 가드레일을 주로 연구·개발하고 있습니다.
           최근 LLM을 다시 공부하기 시작했습니다.</p>
        <table>
          <tr><td>연락처</td><td><a href="mailto:{EMAIL}">{EMAIL}</a></td></tr>
          <tr><td>웹사이트</td><td><a href="{SITE_URL}">{SITE_URL}</a></td></tr>
          <tr><td>저장소</td><td><a href="{REPO_URL}">{REPO_URL}</a></td></tr>
        </table>
      </section>
      <section>
        <h2>이 자료에 대하여</h2>
        <p>이 강의는 누구나 강화학습을 원리부터 배울 수 있도록 <b>공공의 목적으로 공개한 자료</b>입니다.
           학생, 개발자, 연구자, 교사 누구나 무료로 읽고 실습할 수 있고, 학교 수업이나 사내 교육, 스터디 교재로 써도 됩니다.</p>
        <p>글과 그림은 <b>크리에이티브 커먼즈 저작자표시 4.0 국제(CC BY 4.0)</b>, 코드는 <b>MIT 라이선스</b>를 따릅니다.
           출처를 밝히기만 하면 복제, 수정, 재배포, 상업적 이용까지 자유롭게 할 수 있습니다. 옮겨 쓰거나 고쳐 쓸 때는 다음처럼 출처를 밝혀 주세요.</p>
        <div class="cite">출처: 『{BOOK}』, {AUTHOR}, {REPO_URL} (CC BY 4.0)</div>
        <p class="small">아타리 게임 ROM과 에뮬레이터(ALE), Gymnasium, 그림에 실린 게임 화면은 이 라이선스에 포함되지 않으며 각자의 라이선스를 따릅니다.
           자매 강의 『딥러닝으로 배우는 자연어 처리』: <a href="{SISTER_URL}">{SISTER_URL}</a></p>
      </section>
      <section>
        <h2>Claude로 만든 자료입니다</h2>
        <p>이 강의는 Anthropic의 AI인 <b>Claude</b>를 개발 도구 <b>Claude Code</b>에서 활용해 만들었습니다.
           대상 독자와 장 구성, 문체와 형식 같은 큰 방향은 저자가 정하고 결과를 검토했습니다.
           본문과 그림, 계산 코드(rlstudy)와 용어 사전은 Claude가 작성했고, 본문의 숫자는 모두 그 코드를 실제로 실행해 얻었습니다.</p>
        <p>AI가 작성한 자료이므로 틀린 설명이나 어색한 문장이 있을 수 있습니다. 잘못된 곳을 발견하면 저장소의 이슈로 알려 주세요.</p>
        <table><tr><td>GitHub 저장소</td><td><a href="{REPO_URL}">{REPO_URL}</a></td></tr></table>
      </section>
      <p class="small" style="position:absolute; bottom:18mm; left:24mm;">{edition} 판 · 이 PDF는 웹사이트의 내용을 그대로 옮긴 것입니다. 표지는 1막의 빙판길을 건넌 강아지 보리의 발자국입니다.</p>
    </div>"""
    return _page(body, css)


def toc_html(title, groups):
    """차례. groups = [(묶음 제목 또는 None, [(항목 제목, 쪽 번호, 들여쓰기 여부)])]."""
    css = f"""
      .toc {{ padding: 24mm 24mm 18mm; }}
      h2 {{ font-family: 'PDFSerif', serif; font-size: 20pt; margin: 0 0 8mm; }}
      h3 {{ font-family: 'PDFSerif', serif; font-size: 12pt; color: {DATA}; margin: 6mm 0 2mm; }}
      .row {{ display: flex; font-size: 9.6pt; line-height: 1.95; }}
      .row.sub {{ padding-left: 5mm; color: #333; }}
      .row .t {{ flex: 0 1 auto; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      .row .dots {{ flex: 1 1 auto; border-bottom: 0.25mm dotted #b7b0a4; margin: 0 2mm 2.2mm; }}
      .row .p {{ flex: 0 0 auto; color: {INK_2}; font-variant-numeric: tabular-nums; }}
      .sheet.toc {{ height: auto; min-height: 297mm; overflow: visible; }}
    """
    rows = []
    for head, items in groups:
        if head:
            rows.append(f"<h3>{escape(head)}</h3>")
        for name, page, sub in items:
            rows.append(f'<div class="row{" sub" if sub else ""}"><span class="t">{escape(name)}</span>'
                        f'<span class="dots"></span><span class="p">{page}</span></div>')
    return _page(f'<div class="sheet toc"><h2>{escape(title)}</h2>{"".join(rows)}</div>', css)
