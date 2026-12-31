// The host of topic "for": fors.ent as WebAssembly (fors.mjs, made by
// `ent build --shared --web fors.ent host.c -o fors.mjs`). It has the one
// `for` in all sixteen forms; the page asks the one that is put together.
(() => {
  const at = id => document.getElementById(id), PARTS = ["with", "without", "where", "changed"];
  const TEXT = ["with Weed", "without Dry", "where p.height > 2", "on changed p.height"];
  let lib, world, making, form = 0;
  const plants = () => { const a = new Int32Array(lib.HEAPU8.buffer, lib._garden_plants(), 40); return Array.from({ length: 8 }, (_, i) => a.slice(i * 5, i * 5 + 5)); };
  function draw(asked) {
    at("garden").innerHTML = plants().map(([nr, height, weed, dry, seen]) => {
      const x = 44 + nr * 79, top = 196 - height * 34, hot = asked && seen;
      return `<g data-plant="${nr}" style="cursor: pointer"><rect x="${x - 38}" y="10" width="76" height="232" fill="${hot ? "#fff5da" : "#fff"}" stroke="${hot ? "#d1431c" : "none"}" stroke-width="3"/>`
        + `<path d="M${x} 198V${top}" stroke="${dry ? "#aab4b9" : "#15191c"}" stroke-width="4"/><circle cx="${x}" cy="${top}" r="13" fill="${dry ? "#d5dde0" : "#5b9db0"}"/>`
        + `<text x="${x}" y="218" text-anchor="middle" style="font: 600 14px Barlow" fill="#15191c">height ${height}</text>`
        + `<text x="${x}" y="235" text-anchor="middle" style="font: 600 13px Barlow" fill="#d1431c">${[weed ? "Weed" : "", dry ? "Dry" : ""].filter(Boolean).join(", ")}</text></g>`;
    }).join("") + `<path d="M0 200H640" stroke="#15191c" stroke-width="3"/>`;
  }
  const write = () => {
    at("loop").textContent = "for e, p: Plant" + TEXT.map((t, i) => form >> i & 1 ? "\n    " + t : "").join("") + " { .. }";
    PARTS.forEach((p, i) => at("part-" + p).setAttribute("aria-pressed", !!(form >> i & 1)));
  };
  function ask() {
    lib._garden_ask(world, form);
    draw(true);
    const n = plants().filter(p => p[4]).length;
    at("tells").textContent = n === 0 ? "It ran for nobody." : n === 1 ? "It ran for 1 plant." : `It ran for ${n} plants.`;
  }
  const ready = () => making ??= import("./fors.mjs").then(m => m.default()).then(m => { lib = m; world = lib._garden_new(); lib._garden_look(world, -1); draw(); write(); })
    .catch(() => { making = null; at("tells").textContent = "The program could not be loaded. From a file on your disk a browser does not allow it; from a web server it does."; });
  document.addEventListener("click", async e => {
    const plant = e.target.closest?.("#garden [data-plant]"), part = PARTS.indexOf(e.target.id?.replace("part-", ""));
    if (!plant && part < 0 && e.target.id !== "ask") return;
    await ready(); if (!lib) return;
    if (plant) { lib._garden_look(world, +plant.dataset.plant); draw(); at("tells").textContent = "This plant has another height now. Run the for."; }
    else { if (part >= 0) { form ^= 1 << part; write(); } ask(); }
  });
  const opened = () => { if (location.hash === "#for") ready(); };
  addEventListener("hashchange", opened); opened();
})();
