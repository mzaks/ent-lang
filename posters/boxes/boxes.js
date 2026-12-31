// The host of topic "pane": pane.ent as WebAssembly (pane.mjs, made by
// `ent build --shared --web pane.ent host.c -o pane.mjs`). It draws the
// boxes it is given, and hands on what the reader does.
(() => {
  const at = id => document.getElementById(id), N = 11;
  const [WINDOW, SIDE, ROW, REST, HEADER, OPEN, SAVE, CARDS, CARD, BAR, FOOTER] = Array(N).keys();
  const FILL = { [WINDOW]: "#15191c", [SIDE]: "#e3f0f3", [ROW]: "#fff", [HEADER]: "#e3f0f3", [OPEN]: "#0a6b86", [SAVE]: "#0a6b86", [CARD]: "#cfe4ea", [BAR]: "#5b9db0", [FOOTER]: "#e3f0f3" };
  let lib, world, making, rows = 5, below = false, moved = new Set();
  // One frame: the boxes as the program hands them over, outermost first.
  function frame(note) {
    const n = lib._boxes_frame(world), all = new Float32Array(lib.HEAPU8.buffer, lib._boxes_shown(), n * N), boxes = [];
    for (let i = 0; i < n; i++) {
      const [is, x, y, w, h, seenY, seenH, depth, nr, changed, over] = all.subarray(i * N, i * N + N);
      boxes.push({ is, x, y, w, h, seenY, seenH, depth, nr, over, key: nr >= 0 ? "r" + nr : i });
      if (note && changed) moved.add(nr >= 0 ? "r" + nr : i);
    }
    return boxes.sort((a, b) => a.depth - b.depth);
  }
  function draw(boxes) {
    const word = b => b.is === ROW ? `row ${b.nr + 1}` : b.is === OPEN ? "open" : b.is === SAVE ? "save as" : "";
    at("glass").innerHTML = `<clipPath id="side"><rect x="8" y="8" width="120" height="284"/></clipPath>` + boxes.filter(b => b.is in FILL).map(b => {
      const hot = moved.has(b.key), say = word(b), dark = b.is === OPEN || b.is === SAVE;
      return `<g${b.is === ROW ? ' clip-path="url(#side)"' : ""}><rect x="${b.x + 1}" y="${b.y + 1}" width="${Math.max(b.w - 2, 0)}" height="${Math.max(b.h - 2, 0)}" fill="${b.is === ROW && b.over ? "#fff5da" : FILL[b.is]}" stroke="${hot ? "#ff774c" : "none"}" stroke-width="2.5"/>`
        + (say ? `<text x="${b.x + b.w / 2}" y="${b.y + 18}" text-anchor="middle" style="font: 600 14px Barlow" fill="${dark ? "#fff" : "#15191c"}">${say}</text>` : "") + "</g>";
    }).join("");
  }
  // What the reader did, and how many boxes it moved.
  function act(what) {
    moved = new Set(); what();
    const boxes = frame(true); draw(boxes);
    at("tells").textContent = `${boxes.length} boxes. ${moved.size === 1 ? "1 is" : moved.size ? moved.size + " are" : "None is"} at another place or of another size.`;
  }
  const ready = () => making ??= import("./pane.mjs").then(m => m.default()).then(m => { lib = m; world = lib._boxes_new(); lib._boxes_pointer(world, -9, -9, 0); frame(); draw(frame()); })
    .catch(() => { at("tells").textContent = "The window could not be loaded. From a file on your disk a browser does not allow it; from a web server it does."; });
  const place = e => { const r = at("glass").getBoundingClientRect(); return [(e.clientX - r.left) * 640 / r.width, (e.clientY - r.top) * 300 / r.height]; };
  document.addEventListener("input", async e => {
    if (e.target.id !== "wide") return;
    await ready(); if (lib) act(() => lib._boxes_width(world, +e.target.value));
  });
  document.addEventListener("click", async e => {
    const id = e.target.id, pane = e.target.closest?.("#glass");
    if (!pane && !["more", "less", "below"].includes(id)) return;
    await ready(); if (!lib) return;
    if (id === "more") act(() => { if (rows < 9) { rows++; lib._boxes_more(world, 1); } });
    else if (id === "less") act(() => { if (rows > 0) { rows--; lib._boxes_more(world, -1); } });
    else if (id === "below") act(() => { below = !below; e.target.setAttribute("aria-pressed", below); lib._boxes_below(world, below); });
    else {
      // Down and up again; `click` sees it in the frame after the pointer was let go.
      const [x, y] = place(e);
      lib._boxes_pointer(world, x, y, 1); frame(); lib._boxes_pointer(world, x, y, 0); frame();
      act(() => {});
    }
  });
  document.addEventListener("pointermove", e => {
    if (!lib || e.pointerType !== "mouse" || !e.target.closest?.("#glass")) return;
    lib._boxes_pointer(world, ...place(e), 0); frame(); draw(frame());
  });
  const opened = () => { if (location.hash === "#pane") ready(); };
  addEventListener("hashchange", opened); opened();
})();
