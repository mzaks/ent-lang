// Colours for the code on the guide's pages: comments, words of the
// language, names that are called, numbers and texts. Small on purpose:
// two languages, no library.
(function () {
  var words = {
    python: "and as assert break class continue def del elif else except finally for from if import in is lambda not or pass raise return try while with yield None True False",
    ent: "system fn for in if else let var mut where by turn run_if spawn component unique buffer import return loop until while break continue true false as and or not capacity asset schedule"
  };
  var comment = { python: "#[^\\n]*", ent: "//[^\\n]*" };
  function escape(text) {
    return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  document.querySelectorAll("pre code[data-lang]").forEach(function (code) {
    var lang = code.dataset.lang, known = {};
    if (!words[lang]) return;
    words[lang].split(" ").forEach(function (w) { known[w] = true; });
    var parts = new RegExp("(" + comment[lang] + ")|(\"(?:[^\"\\\\\\n]|\\\\.)*\"|'(?:[^'\\\\\\n]|\\\\.)*')|" +
      "(\\b\\d+(?:\\.\\d+)?\\b)|([A-Za-z_][A-Za-z0-9_]*)(?=(\\s*\\()?)", "g");
    var text = code.textContent, out = "", last = 0, m;
    while ((m = parts.exec(text))) {
      out += escape(text.slice(last, m.index));
      var kind = m[1] ? "c" : m[2] ? "s" : m[3] ? "n" :
                 known[m[4]] ? "k" : m[5] !== undefined ? "f" :
                 /^[A-Z]/.test(m[4]) ? "t" : "";
      out += kind ? '<span class="hl-' + kind + '">' + escape(m[0]) + "</span>" : escape(m[0]);
      last = m.index + m[0].length;
    }
    code.innerHTML = out + escape(text.slice(last));
  });
})();

// A scrolling trace on a panel's canvas: lines of values in 0..1 against
// time, newest at the right.
function Scope(canvas, lines, seconds, labels) {
  var g = canvas.getContext("2d"), data = lines.map(function () { return []; }), marks = [];
  var keep = 900;
  canvas.classList.add("scope");
  this.push = function (values, mark) {
    values.forEach(function (v, i) { data[i].push(v); if (data[i].length > keep) data[i].shift(); });
    marks.push(mark || 0); if (marks.length > keep) marks.shift();
  };
  this.draw = function () {
    // (As large as it is shown, so that its words stay readable on a phone.)
    var r = window.devicePixelRatio || 1, W = Math.round(canvas.clientWidth * r), H = Math.round(canvas.clientHeight * r);
    if (!W || !H) return;
    if (canvas.width != W || canvas.height != H) { canvas.width = W; canvas.height = H; }
    var left = 74 * r, top = 14 * r, bottom = H - 22 * r;
    g.fillStyle = "#0F1C2E"; g.fillRect(0, 0, W, H);
    g.font = "500 " + (12 * r) + "px system-ui, sans-serif"; g.textBaseline = "middle"; g.textAlign = "right";
    labels.forEach(function (l) {
      var y = bottom - l[0] * (bottom - top);
      g.strokeStyle = l[2] || "#22395a"; g.lineWidth = r; g.setLineDash(l[2] ? [6 * r, 5 * r] : []);
      g.beginPath(); g.moveTo(left, y); g.lineTo(W, y); g.stroke(); g.setLineDash([]);
      g.fillStyle = "#9fb0c6"; g.fillText(l[1], left - 6 * r, y);
    });
    var n = data[0].length, dx = (W - left) / keep, x0 = W - n * dx;
    for (var k = 0; k < n; k++) if (marks[k]) {
      g.fillStyle = "rgba(255, 143, 177, 0.35)"; g.fillRect(x0 + k * dx, bottom + 4 * r, Math.max(2 * r, dx * marks[k]), 8 * r);
    }
    lines.forEach(function (colour, i) {
      g.strokeStyle = colour; g.lineWidth = (i ? 2 : 2.5) * r; g.lineJoin = "round"; g.beginPath();
      for (var k = 0; k < n; k++) {
        var y = bottom - Math.max(-0.05, Math.min(1.08, data[i][k])) * (bottom - top);
        if (k) g.lineTo(x0 + k * dx, y); else g.moveTo(x0 + k * dx, y);
      }
      g.stroke();
    });
    g.fillStyle = "#9fb0c6"; g.textAlign = "right"; g.textBaseline = "alphabetic";
    g.fillText(seconds, W - 8 * r, H - 6 * r);
  };
}
