// 넓은 화면에서 왼쪽 메뉴(사이트 목차)와 오른쪽 목차(이 페이지의 목차)를 접고 펼치는 버튼.
// 고른 상태는 브라우저에 기억해 다른 페이지에서도 유지한다. 접어도 본문은 페이지 가운데에 그대로 둔다(extra.css).
(function () {
  var LINES_ARROW_RIGHT = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M3 4h18v2H3V4m0 7h12v2H3v-2m0 7h18v2H3v-2m15-9 4 3-4 3V9z"/></svg>';
  var LINES_ARROW_LEFT = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M3 4h18v2H3V4m6 7h12v2H9v-2m-6 7h18v2H3v-2m4-9-4 3 4 3V9z"/></svg>';
  var TOGGLES = [
    { key: "llmstudy-nav-collapsed", bodyClass: "nav-collapsed", btnClass: "nav-toggle", before: ".md-header__title",
      label: ["왼쪽 메뉴 접기", "왼쪽 메뉴 펼치기"], icon: [LINES_ARROW_LEFT, LINES_ARROW_RIGHT] },
    { key: "llmstudy-toc-collapsed", bodyClass: "toc-collapsed", btnClass: "toc-toggle", before: ".md-header__source",
      label: ["오른쪽 목차 접기", "오른쪽 목차 펼치기"], icon: [LINES_ARROW_RIGHT, LINES_ARROW_LEFT] },
  ];

  function load(key) { try { return localStorage.getItem(key) === "1"; } catch (e) { return false; } }
  function store(key, on) { try { localStorage.setItem(key, on ? "1" : "0"); } catch (e) { /* 저장할 수 없으면 이 페이지에서만 */ } }

  function apply(t, collapsed) {
    document.body.classList.toggle(t.bodyClass, collapsed);
    var btn = document.querySelector("." + t.btnClass);
    if (!btn) return;
    var i = collapsed ? 1 : 0;
    btn.innerHTML = t.icon[i];
    btn.title = t.label[i];
    btn.setAttribute("aria-label", t.label[i]);
    btn.setAttribute("aria-pressed", collapsed ? "true" : "false");
  }

  function setup() {
    var inner = document.querySelector(".md-header__inner");
    TOGGLES.forEach(function (t) {
      if (inner && !inner.querySelector("." + t.btnClass)) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "md-header__button md-icon " + t.btnClass;
        btn.addEventListener("click", function () {
          var collapsed = !document.body.classList.contains(t.bodyClass);
          store(t.key, collapsed);
          apply(t, collapsed);
        });
        inner.insertBefore(btn, inner.querySelector(t.before));   // 찾지 못하면 맨 끝에 붙는다
      }
      apply(t, load(t.key));
    });
  }

  if (typeof document$ !== "undefined") { document$.subscribe(setup); }
  else if (document.readyState === "loading") { document.addEventListener("DOMContentLoaded", setup); }
  else { setup(); }
})();
