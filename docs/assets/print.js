// 인쇄(PDF로 저장 포함)할 때는 접어 둔 답(<details>)을 모두 펼쳐 종이에도 나오게 하고, 인쇄가 끝나면 원래대로 접는다.
(function () {
  var opened = [];
  // 굵은 글만으로 된 문단('① 수식', '핵심 수식 ② — …' 같은 이름표)에 keep-next를 달아 뒤의 내용과 같은 쪽에 둔다(extra.css).
  // CSS만으로는 '굵은 글 하나가 든 보통 문단'과 구별할 수 없어 글자를 견주어 고른다. PDF를 만들 때도 이 함수를 쓴다.
  window.markLabels = function () {
    document.querySelectorAll("article p").forEach(function (p) {
      var s = p.querySelector(":scope > strong");
      if (s && p.children.length === 1 && p.textContent.trim() === s.textContent.trim()) p.classList.add("keep-next");
    });
  };
  window.addEventListener("beforeprint", function () {
    window.markLabels();
    opened = [];
    document.querySelectorAll("article details:not([open])").forEach(function (d) { d.open = true; opened.push(d); });
  });
  window.addEventListener("afterprint", function () {
    opened.forEach(function (d) { d.open = false; });
    opened = [];
  });
})();
