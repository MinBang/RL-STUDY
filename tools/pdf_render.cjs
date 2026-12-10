// build_pdf.py가 부르는 도우미: 만들어 둔 웹사이트(docs/)의 페이지를 브라우저로 열어 A4 PDF로 인쇄한다.
// 사용: node tools/pdf_render.cjs <작업 목록 JSON>
//   JSON: { base, site, cacheDir, jobs: [{ url | html, out, footer }] }
//   - base: 로컬 서버 주소(예: http://127.0.0.1:8123/), site: 실제 사이트 주소(PDF 속 링크를 이 주소로 바꾼다)
//   - cacheDir: PDF용으로 줄여 둔 그림(JPEG)이 있는 폴더. 같은 경로의 파일이 있으면 원본 PNG 대신 쓴다
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

// PDF에는 고정 글꼴(나눔고딕, DejaVu Sans Mono)을 쓴다. 웹 글꼴(Noto Sans KR)은 가변 글꼴이라 PDF에 글꼴로 넣지 못하고
// 글자 하나하나를 그림처럼 그려 넣어 파일이 커지기 때문이다.
function fontCSS(base) {
  const u = (f) => `url("${base}__pdf_fonts/${f}")`;
  return `@font-face { font-family: "PDFKR"; src: ${u("NanumGothicLight.ttf")}; font-weight: 300; }
    @font-face { font-family: "PDFKR"; src: ${u("NanumGothic-Regular.ttf")}; font-weight: 400; }
    @font-face { font-family: "PDFKR"; src: ${u("NanumGothic-Bold.ttf")}; font-weight: 700; }
    @font-face { font-family: "PDFMono"; src: ${u("DejaVuSansMono.ttf")}; font-weight: 400; }
    @font-face { font-family: "PDFMono"; src: ${u("DejaVuSansMono-Bold.ttf")}; font-weight: 700; }
    @font-face { font-family: "PDFSerif"; src: ${u("NanumMyeongjo-Regular.ttf")}; font-weight: 400; }
    @font-face { font-family: "PDFSerif"; src: ${u("NanumMyeongjo-Bold.ttf")}; font-weight: 700; }
    @font-face { font-family: "PDFSerif"; src: ${u("NanumMyeongjo-ExtraBold.ttf")}; font-weight: 800; }
    :root, [data-md-color-scheme] { --md-text-font: "PDFKR"; --md-code-font: "PDFMono"; }
    body, .md-typeset { font-family: "PDFKR", sans-serif; }
    code, pre, kbd, .md-typeset code, .md-typeset pre { font-family: "PDFMono", "PDFKR", monospace; }`;
}

// 아래 여백의 글: 책 이름과 장 제목. 쪽 번호는 넣지 않는다(여러 장을 한 권으로 합치면 장마다 새로 세는 번호가 차례와 어긋나므로,
// 쪽 번호는 PDF 뷰어의 번호와 차례를 쓴다).
function footer(text) {
  return `<div style="font-family:sans-serif;font-size:7.5px;color:#888;width:100%;padding:0 14mm;">${text}</div>`;
}

(async () => {
  const job = JSON.parse(fs.readFileSync(process.argv[2], "utf-8"));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1100, height: 1400 } });
  await page.route("**/*", async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    if (url.hostname.endsWith("fonts.googleapis.com") || url.hostname.endsWith("fonts.gstatic.com")) return route.abort();
    if (url.pathname.startsWith("/__pdf_fonts/")) {
      return route.fulfill({ path: job.fonts[url.pathname.slice("/__pdf_fonts/".length)], contentType: "font/ttf" });
    }
    if (req.resourceType() === "image" && req.url().startsWith(job.base)) {
      const rel = decodeURIComponent(new URL(req.url()).pathname).replace(/^\//, "");
      const cached = path.join(job.cacheDir, rel);
      if (fs.existsSync(cached)) {
        return route.fulfill({ path: cached, contentType: "image/jpeg" });
      }
    }
    return route.continue();
  });
  // 본문 페이지는 종이 폭(A4에서 좌우 여백 14mm를 뺀 182mm = 688px)을 배율 0.85로 나눈 폭(810px)에서 배치한다.
  // 창 폭이 이보다 넓으면 넓게 배치한 뒤 줄여 찍어서, 글이 작아지고 본문이 쪽의 가운데에 좁게 모인다.
  const SCALE = 0.85;
  for (const j of job.jobs) {
    await page.setViewportSize(j.html ? { width: 794, height: 1123 } : { width: Math.round(688 / SCALE), height: 1200 });
    if (j.html) {
      await page.setContent(j.html, { waitUntil: "networkidle" });
    } else {
      await page.goto(j.url, { waitUntil: "networkidle" });
    }
    await page.emulateMedia({ media: "print" });
    await page.addStyleTag({ content: fontCSS(job.base) });
    await page.evaluate(([base, site, brk]) => {
      document.querySelectorAll("details").forEach((d) => { d.open = true; });           // 접어 둔 답도 PDF에 싣는다
      if (window.markLabels) window.markLabels();                                          // 이름표 문단은 뒤 내용과 붙인다(print.js)
      document.querySelectorAll("a[href]").forEach((a) => {                                // 링크는 실제 사이트 주소로
        if (a.href.startsWith(base)) a.href = site + a.href.slice(base.length);
      });
      document.querySelectorAll("img[loading=lazy]").forEach((img) => { img.loading = "eager"; });
      // 절(h2)은 이어서 흐르게 두고, build_pdf.py가 앞선 인쇄에서 '쪽 아래 20% 안에서 시작한다'고 찾아낸 절만 새 쪽에서 시작한다
      const want = new Set(brk || []);
      document.querySelectorAll("article h2").forEach((h) => {
        if (want.has(h.textContent.replace(/[\s¶]/g, ""))) h.style.breakBefore = "page";
      });
      // 장 끝의 '→ 다음: …' 줄은 앞 문단과 함께 둔다(앞 문단의 마지막 몇 줄이 함께 넘어간다)
      document.querySelectorAll("article p").forEach((p) => {
        if (/^→\s*(다음|처음으로)/.test(p.textContent.trim())) p.style.breakBefore = "avoid-page";
      });
      // 제목 바로 뒤에 그림이 오면 제목과 그림을 한 덩어리로 묶는다(그림만 다음 쪽으로 넘어가 제목이 홀로 남지 않게)
      document.querySelectorAll("article h2, article h3, article h4").forEach((h) => {
        const next = h.nextElementSibling;
        if (next && next.matches("p") && next.querySelector(":scope > img")) {
          const box = document.createElement("div");
          box.style.breakInside = "avoid";
          h.parentNode.insertBefore(box, h);
          box.appendChild(h);
          box.appendChild(next);
        }
      });
    }, [job.base, job.site, j.breakBefore || []]);
    const failed = await page.evaluate(async () => {
      const bad = [];
      for (const f of ["16px PDFKR", "bold 16px PDFKR", "300 16px PDFKR", "16px PDFMono", "16px PDFSerif", "bold 16px PDFSerif", "800 16px PDFSerif"]) {
        try { await document.fonts.load(f, "가A"); } catch (e) { bad.push(f + ": " + e.message); }
      }
      await document.fonts.ready;
      return bad;
    });
    if (failed.length) console.error("\n글꼴을 불러오지 못했습니다:", j.url || "html", failed);
    await page.waitForLoadState("networkidle");
    // 표지·저자 소개·차례(html)는 쪽 전체를 직접 꾸미므로 여백 없이, 본문 페이지는 A4 여백과 아래 글을 둔다
    await page.pdf(j.html
      ? { path: j.out, format: "A4", printBackground: true, preferCSSPageSize: true, margin: { top: 0, bottom: 0, left: 0, right: 0 } }
      : { path: j.out, format: "A4", printBackground: true, scale: SCALE, margin: { top: "16mm", bottom: "16mm", left: "14mm", right: "14mm" },
          displayHeaderFooter: true, headerTemplate: "<div></div>", footerTemplate: footer(j.footer || "") });
    process.stdout.write(".");
  }
  process.stdout.write("\n");
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
