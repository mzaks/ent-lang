// The host of topic "learn": pool.ent as WebAssembly (pool.mjs, made by
// `ent build --shared --web pool.ent host.c -o pool.mjs`).
(() => {
  const at = id => document.getElementById(id), N = 12;
  let lib, world, chosen = 0, frame = 0, making, going = false;
  const floats = name => new Float32Array(lib.HEAPU8.buffer, lib["_pool_" + name](world), N);
  const bools = name => new Uint8Array(lib.HEAPU8.buffer, lib["_pool_" + name](world), N);
  const place = i => {
    const s = bools("swims")[i], f = bools("flies")[i];
    return [floats("x")[i] % 1000 * .7, s && f ? 118 : f ? 34 + i % 3 * 22 : s ? 160 + i % 3 * 24 : 128];
  };
  function draw() {
    const box = at("pond"), pen = box.getContext("2d"), s = bools("swims"), f = bools("flies");
    pen.fillStyle = "#e3f0f3"; pen.fillRect(0, 0, 700, 240); pen.fillStyle = "#a9cfd8"; pen.fillRect(0, 125, 700, 115);
    for (let i = 0; i < N; i++) {
      const [x, y] = place(i);
      pen.fillStyle = i === chosen ? "#d1401a" : "#14181b"; pen.strokeStyle = pen.fillStyle; pen.lineWidth = 3;
      pen.beginPath(); pen.ellipse(x, y, 13, 7, 0, 0, 7); pen.fill();
      if (s[i]) { pen.beginPath(); pen.moveTo(x - 10, y); pen.lineTo(x - 21, y - 7); pen.lineTo(x - 21, y + 7); pen.fill(); }
      if (f[i]) { const up = Math.sin(frame / 5 + i) * 12; pen.beginPath(); pen.moveTo(x - 13, y - 6 - up); pen.lineTo(x, y - 4); pen.lineTo(x + 13, y - 6 - up); pen.stroke(); }
      pen.fillStyle = "#fff"; pen.fillRect(x + 6, y - 3, 3, 3);
    }
    at("who").textContent = `Animal ${chosen} has Place, Energy (${floats("left")[chosen].toFixed(1)})` + (s[chosen] ? ", Swims" : "") + (f[chosen] ? ", Flies" : "") + "."
      + (s[chosen] || f[chosen] ? "" : " No system moves it.");
    at("swims").textContent = s[chosen] ? "Take Swims away" : "Give it Swims";
    at("flies").textContent = f[chosen] ? "Take Flies away" : "Give it Flies";
  }
  const pause = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  function go() {
    if (!at("pond").offsetParent) { going = false; return; }
    lib._pool_frame(world); frame++; draw();
    if (pause()) { going = false; return; }
    requestAnimationFrame(go);
  }
  const start = () => { if (!going) { going = true; requestAnimationFrame(go); } };
  const ready = () => making ??= import("./pool.mjs").then(m => m.default()).then(m => { lib = m; world = lib._pool_new(); })
    .catch(() => { at("who").textContent = "The pond could not be loaded. From a file on your disk a browser does not allow it; from a web server it does."; });
  document.addEventListener("click", async e => {
    const id = e.target.id;
    if (!["swims", "flies", "pond", "next"].includes(id)) return;
    await ready(); if (!lib) return;
    if (id === "next") chosen = (chosen + 1) % N;
    else if (id === "pond") {
      const r = e.target.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * 700, y = (e.clientY - r.top) / r.height * 240;
      const far = i => { const [a, b] = place(i); return (a - x) ** 2 + (b - y) ** 2; };
      for (let i = 0; i < N; i++) if (far(i) < far(chosen)) chosen = i;
    } else {
      const s = bools("swims")[chosen], f = bools("flies")[chosen];
      lib._pool_wish(world, chosen, id === "swims" ? !s : s, id === "flies" ? !f : f);
    }
    draw(); start();
  });
  const opened = async () => { if (location.hash !== "#learn") return; await ready(); if (lib) start(); };
  addEventListener("hashchange", opened); opened();
})();
