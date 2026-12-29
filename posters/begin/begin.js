// The model of topic "imports": in which order the worlds run, as
// lib/Ent/Import/Parser.cpp has it (a module is finished after those it
// imports, in the order of its lines). Checked against 18 real builds.
const order = (lines, also) => {
  const imports = { game: lines, space: [], ships: ["space"], stones: ["space"] };
  if (also) imports[also] = ["space", also == "ships" ? "stones" : "ships"];
  const done = [];
  const visit = m => { if (done.includes(m)) return; imports[m].forEach(visit); done.push(m); };
  visit("game");
  return done;
};
const outcome = done => {
  const last = done.filter(m => m == "ships" || m == "stones");
  return { size: last[1] == "ships" ? 100 : 200, things: [...last.map(m => m == "ships" ? "Ship" : "Stone"), "Moon"] };
};
if (typeof document == "undefined") Object.assign(globalThis, { order, outcome });
else {
  const lines = ["space", "ships", "stones"], at = id => document.getElementById(id);
  const says = { space: "finds the size at 10", ships: "sets the size to 100, spawns a ship", stones: "sets the size to 200, spawns a stone", game: "the program itself, spawns a moon" };
  const draw = () => {
    if (!at("lines")) return;
    at("lines").innerHTML = lines.map((m, i) => `<div class="row" style="align-items: center; margin: 4px 0"><code style="width: 9em">import ${m}</code><button type="button" data-up="${i}"${i ? "" : " disabled"} aria-label="Move import ${m} up">Up</button></div>`).join("");
    const done = order(lines, at("also").value), end = outcome(done);
    at("order").innerHTML = done.map(m => `<li><b>${m}</b>: ${says[m]}</li>`).join("");
    at("end").textContent = `Then main begins. The size is ${end.size}, and the for meets ${end.things.join(", ")}.`;
  };
  document.addEventListener("click", e => {
    const i = +(e.target.dataset?.up ?? 0);
    if (!i) return;
    [lines[i - 1], lines[i]] = [lines[i], lines[i - 1]]; draw();
  });
  document.addEventListener("change", e => { if (e.target.id == "also") draw(); });
  addEventListener("hashchange", () => setTimeout(draw)); draw();
}
