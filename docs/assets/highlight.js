// 형광펜: 본문을 드래그해 고른 글을 노랗게 칠한다.
// 칠한 곳은 페이지마다 이 브라우저(localStorage)에만 저장된다. 서버로 보내지 않으므로 다른 기기·브라우저와는 공유되지 않는다.
// 위치는 '본문 글자 몇 번째부터 몇 번째까지'로 저장하고, 본문이 바뀌어 위치가 어긋나면 같은 글을 찾아 다시 칠한다.
(function () {
  var PREFIX = "llmstudy-hl:";
  // 수식(KaTeX), 제목 옆 ¶ 링크, 버튼처럼 칠하지 않을 곳
  var SKIP = ".katex, .katex-display, .headerlink, .md-content__button, .nb-links, .hl-ui, script, style";
  var root = null, ui = null, pending = null;

  function key() { return PREFIX + location.pathname; }
  function load() { try { return JSON.parse(localStorage.getItem(key()) || "[]"); } catch (e) { return []; } }
  function save(list) {
    try { if (list.length) localStorage.setItem(key(), JSON.stringify(list)); else localStorage.removeItem(key()); }
    catch (e) { /* 저장할 수 없으면 이 화면에서만 칠한다 */ }
  }

  // 본문의 글자 조각(텍스트 노드)을 차례로 모으고, 각 조각이 본문 전체에서 몇 번째 글자부터인지 적는다
  function textNodes() {
    var out = [], pos = 0;
    var walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) {
        var p = n.parentElement;
        return p && p.closest(SKIP) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT;
      }
    });
    for (var n = walker.nextNode(); n; n = walker.nextNode()) { out.push({ node: n, start: pos }); pos += n.data.length; }
    return out;
  }

  // 고른 범위 → { start, end, text }
  function rangeToOffsets(range) {
    var first = null, last = null, text = "";
    textNodes().forEach(function (it) {
      if (!range.intersectsNode(it.node)) return;
      var s = it.node === range.startContainer ? range.startOffset : 0;
      var e = it.node === range.endContainer ? range.endOffset : it.node.data.length;
      if (e <= s) return;
      if (first === null) first = it.start + s;
      last = it.start + e;
      text += it.node.data.slice(s, e);
    });
    return first === null ? null : { start: first, end: last, text: text };
  }

  function wrap(node, s, e, id) {
    if (e < node.data.length) node.splitText(e);
    var mid = s > 0 ? node.splitText(s) : node;
    var mark = document.createElement("mark");
    mark.className = "user-hl";
    mark.setAttribute("data-hl", id);
    mid.parentNode.insertBefore(mark, mid);
    mark.appendChild(mid);
  }

  // 저장된 형광펜 하나를 칠한다. 위치가 어긋났으면 같은 글을 찾아 칠하고, 찾지 못하면 false
  function paint(h) {
    var nodes = textNodes(), pieces = [];
    nodes.forEach(function (it) {
      var a = Math.max(h.start, it.start), b = Math.min(h.end, it.start + it.node.data.length);
      if (b > a) pieces.push({ node: it.node, s: a - it.start, e: b - it.start });
    });
    var found = pieces.map(function (p) { return p.node.data.slice(p.s, p.e); }).join("");
    if (found !== h.text) {
      var full = nodes.map(function (it) { return it.node.data; }).join("");
      var at = full.indexOf(h.text);
      if (at < 0) return false;
      h.start = at; h.end = at + h.text.length;
      return paint(h);
    }
    pieces.forEach(function (p) {
      if (p.node.data.slice(p.s, p.e).trim()) wrap(p.node, p.s, p.e, h.id);   // 줄바꿈만 있는 조각은 칠하지 않는다
    });
    return true;
  }

  function unpaint(id) {
    root.querySelectorAll('mark.user-hl[data-hl="' + id + '"]').forEach(function (m) {
      var p = m.parentNode;
      while (m.firstChild) p.insertBefore(m.firstChild, m);
      p.removeChild(m);
      p.normalize();
    });
  }

  // ---------------------------------------------------------------- 떠 있는 작은 버튼
  function hideUI() { if (ui) ui.style.display = "none"; pending = null; }

  function showUI(rect, buttons) {
    if (!ui) {
      ui = document.createElement("div");
      ui.className = "hl-ui";
      ui.setAttribute("role", "toolbar");
      document.body.appendChild(ui);
      // 버튼을 눌러도 고른 범위가 풀리지 않게 한다
      ui.addEventListener("mousedown", function (e) { e.preventDefault(); });
    }
    ui.innerHTML = "";
    buttons.forEach(function (b) {
      var el = document.createElement("button");
      el.type = "button";
      el.textContent = b.label;
      if (b.title) el.title = b.title;
      el.addEventListener("click", function (e) { e.preventDefault(); e.stopPropagation(); b.run(); hideUI(); });
      ui.appendChild(el);
    });
    ui.style.display = "flex";
    var top = rect.top + window.scrollY - ui.offsetHeight - 8;
    if (top < window.scrollY + 4) top = rect.bottom + window.scrollY + 8;
    var left = rect.left + window.scrollX + rect.width / 2 - ui.offsetWidth / 2;
    left = Math.max(window.scrollX + 4, Math.min(left, window.scrollX + document.documentElement.clientWidth - ui.offsetWidth - 4));
    ui.style.top = top + "px";
    ui.style.left = left + "px";
  }

  function onSelect() {
    var sel = window.getSelection();
    if (!sel || !sel.rangeCount || sel.isCollapsed) { if (!pending || pending.type !== "erase") hideUI(); return; }
    var range = sel.getRangeAt(0);
    if (!root.contains(range.commonAncestorContainer)) { hideUI(); return; }
    var off = rangeToOffsets(range);
    if (!off || !off.text.trim()) { hideUI(); return; }
    pending = { type: "add", off: off };
    showUI(range.getBoundingClientRect(), [{
      label: "형광펜", title: "고른 글을 노랗게 칠합니다(이 브라우저에만 저장)",
      run: function () {
        var h = { id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6), start: off.start, end: off.end, text: off.text };
        if (paint(h)) { var list = load(); list.push(h); save(list); }
        window.getSelection().removeAllRanges();
      }
    }]);
  }

  function onClickMark(e) {
    var mark = e.target.closest && e.target.closest("mark.user-hl");
    if (!mark) return;
    var sel = window.getSelection();
    if (sel && !sel.isCollapsed) return;
    var id = mark.getAttribute("data-hl");
    pending = { type: "erase" };
    showUI(mark.getBoundingClientRect(), [
      { label: "지우기", title: "이 형광펜을 지웁니다", run: function () {
        unpaint(id); save(load().filter(function (h) { return h.id !== id; }));
      } },
      { label: "이 페이지 모두 지우기", title: "이 페이지의 형광펜을 모두 지웁니다", run: function () {
        load().forEach(function (h) { unpaint(h.id); }); save([]);
      } },
    ]);
  }

  function setup() {
    root = document.querySelector("article.md-content__inner");
    if (!root) return;
    var list = load(), kept = list.filter(paint);
    if (list.length) save(kept);   // 위치를 다시 찾은 형광펜은 새 위치로, 본문이 바뀌어 찾을 수 없게 된 형광펜은 빼고 저장
    if (root.dataset.hlReady) return;
    root.dataset.hlReady = "1";
    document.addEventListener("mouseup", function () { setTimeout(onSelect, 0); });
    document.addEventListener("keyup", function (e) { if (e.shiftKey) setTimeout(onSelect, 0); });
    document.addEventListener("touchend", function () { setTimeout(onSelect, 250); });
    root.addEventListener("click", onClickMark);
    document.addEventListener("mousedown", function (e) { if (ui && !ui.contains(e.target)) { if (!(e.target.closest && e.target.closest("mark.user-hl"))) hideUI(); } });
    window.addEventListener("resize", hideUI);
  }

  // 수식(KaTeX)을 다 그린 뒤에 칠해야 글자 위치가 맞는다. katex-init.js가 먼저 구독하므로 그 다음에 실행된다
  if (typeof document$ !== "undefined") { document$.subscribe(setup); }
  else if (document.readyState === "loading") { document.addEventListener("DOMContentLoaded", setup); }
  else { setup(); }
})();
