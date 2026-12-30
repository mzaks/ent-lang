// The host of topic "bytes": type.ent as WebAssembly (type.mjs, made by
// `ent build --shared --web type.ent host.c -o type.mjs`).
(() => {
  const at = id => document.getElementById(id), NS = "http://www.w3.org/2000/svg";
  let lib, world, making;
  function draw() {
    let bytes = new TextEncoder().encode(at("typed").value), cut = false;
    if (bytes.length > 24) { bytes = bytes.slice(0, 24); cut = true; }
    new Uint8Array(lib.HEAPU8.buffer, lib._words_typed(world), 62).set(bytes);
    lib._words_take(world, bytes.length);
    const n = lib._words_tight_length(world), tight = new Uint8Array(lib.HEAPU8.buffer, lib._words_tight(world), 6).slice(0, n);
    // Which letter a byte belongs to: a byte 10xxxxxx goes on with the one before.
    let letter = -1;
    const cells = Array.from(bytes, (b, i) => {
      if ((b & 0xC0) !== 0x80) letter++;
      const x = i * 28 + 1, inside = i < 6;
      return `<rect x="${x}" y="1" width="26" height="30" fill="${letter % 2 ? "#a9cfd8" : "#e3f0f3"}" stroke="${inside ? "#14181b" : "#aab4b9"}" stroke-width="${inside ? 2 : 1}"/><text x="${x + 13}" y="21" text-anchor="middle" style="font: 500 12px 'JetBrains Mono', monospace" fill="#14181b">${b}</text>`;
    }).join("");
    at("bytes").innerHTML = cells;
    const letters = [...at("typed").value].length, shown = new TextDecoder().decode(tight), at_ = lib._words_at(world);
    at("tells").textContent = (cut ? "Only the first 24 bytes are taken. " : "") + `${bytes.length} bytes${cut ? "" : `, ${letters} characters`}. In a text[6]: “${shown}”` + (shown.includes("\uFFFD") ? ", and the last one is broken." : ".")
      + (at_ >= 0 ? ` find() has “ü” at byte ${at_}.` : " There is no “ü” in it.") + (lib._words_same(world) ? " Both texts are the same." : " The two texts are no longer the same.");
  }
  const ready = () => making ??= import("./type.mjs").then(m => m.default()).then(m => { lib = m; world = lib._words_new(); draw(); })
    .catch(() => { at("tells").textContent = "This could not be loaded. From a file on your disk a browser does not allow it; from a web server it does."; });
  document.addEventListener("input", async e => { if (e.target.id !== "typed") return; await ready(); if (lib) draw(); });
  document.addEventListener("click", async e => {
    if (!e.target.dataset?.word) return;
    at("typed").value = e.target.dataset.word; await ready(); if (lib) draw();
  });
  const opened = () => { if (location.hash === "#bytes") ready(); };
  addEventListener("hashchange", opened); opened();
})();
