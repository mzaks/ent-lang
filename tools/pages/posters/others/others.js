// The host of the topic "choose": pick what you need, and the table on the
// poster says who has it. Only the table knows; nothing is kept twice.
(() => {
  const names = [...document.querySelectorAll('.all7 thead th')].map(t => t.textContent);
  const rows = [...document.querySelectorAll('.all7 [data-row]')].map(r => ({
    name: r.querySelector('th').textContent,
    cells: [...r.querySelectorAll('td')].map(d => ({ mark: d.dataset.mark, says: d.textContent }))
  }));
  const needs = document.getElementById('needs'), who = document.getElementById('who');
  const picked = new Set();
  const line = (name, text) => {
    const d = document.createElement('div'), b = document.createElement('b'), s = document.createElement('span');
    b.textContent = name; s.textContent = text; d.append(b, s); who.append(d);
  };
  const show = () => {
    who.replaceChildren();
    if (!picked.size) { who.textContent = 'Pick one or more.'; return; }
    const rest = names.map((name, i) => {
      const open = rows.filter((r, k) => picked.has(k) && r.cells[i].mark !== '2');
      const worst = open.some(r => r.cells[i].mark === '0') ? 2 : open.length ? 1 : 0;
      return { name, worst, count: open.length, text: open.length
        ? open.map(r => `${r.name}: ${r.cells[i].says}`).join('. ') + '.' : 'Has all of it.' };
    });
    rest.sort((a, b) => a.worst - b.worst || a.count - b.count);
    for (const r of rest) line(r.name, r.text);
  };
  rows.forEach((r, k) => {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = r.name;
    b.setAttribute('aria-pressed', 'false');
    b.onclick = () => {
      if (!picked.delete(k)) picked.add(k);
      b.setAttribute('aria-pressed', String(picked.has(k)));
      show();
    };
    needs.append(b);
  });
  show();
})();
