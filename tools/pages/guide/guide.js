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
