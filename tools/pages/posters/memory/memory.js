// The things to try on the memory poster (tools/pages/posters/memory).
{
  const $ = i => document.getElementById(i), num = n => n.toLocaleString('en-US')
  const cell = (text, kind) => `<div class="cell ${kind || ''}">${text}</div>`
  const mib = b => b < 1048576 ? num(Math.round(b / 1024)) + ' KiB' : (b / 1048576).toFixed(1) + ' MiB'

  // Which fields a `for` reads.
  const fors = [['age', 'for p: mut Person { p.age += 1 }'], ['home', 'for p: Person { .. p.home .. }'], ['age home', 'both']]
  const reads = i => {
    const used = fors[i][0].split(' ')
    $('fields').innerHTML = ['age', 'home', 'job', 'x', 'y'].map(f => cell(f) + Array.from({ length: 8 }, (_, r) => cell(r, used.includes(f) ? 'full' : 'hatch')).join('')).join('')
    $('readsay').textContent = `Of 20 bytes a row it reads ${used.length * 4}. The other arrays are not touched.`
    document.querySelectorAll('#reads button').forEach((b, k) => b.setAttribute('aria-pressed', k === i))
  }
  fors.forEach(([f], i) => {
    const b = document.createElement('button'); b.type = 'button'
    b.textContent = f.replace(' ', ' and '); b.onclick = () => reads(i); $('reads').append(b)
  })
  reads(0)

  // Pages: two columns of 4 bytes, a million rows, in pages of 4 KB.
  const all = Math.ceil(4e6 / 4096)
  const pages = () => {
    const rows = +$('rows').value, one = Math.ceil(rows * 4 / 4096), shown = 100, lit = Math.ceil(one / all * shown)
    $('pages').innerHTML = Array.from({ length: shown }, (_, i) => `<div style="height: 22px; ${i < lit ? 'background: var(--ram)' : 'border: 1px solid var(--line)'}" class="${i < lit ? '' : 'hatch'}"></div>`).join('')
    $('pagesay').textContent = `${num(rows)} rows: ${mib(2 * one * 4096)} in RAM, of ${mib(8e6)} reserved. That is ${num(one)} pages for each of the two columns; a square is about ${Math.round(all / shown)} of them.`
  }
  $('rows').oninput = pages
  pages()

  // Measured 2026-12-27 on Linux, a Ryzen AI 9 HX 370, by the pages of the
  // world present while it ran: [name, note, reserved MiB, in RAM MiB]
  // for archetypes, relations, buffers (and indexes), lists; then the
  // whole in RAM, and the room for sorting in the relations.
  const runs = [
    ['Epidemic, a million people, one core', [147.9, 1098.9, 72.9, 1414.5], [118, 407.5, 12.2, 4.8], 550, 165],
    ['Epidemic, 8 threads', [147.9, 1098.9, 72.9, 1414.5], [118, 407.5, 12.2, 21], 566, 165],
    ['Epidemic, contact tracing, 8 threads', [147.9, 1098.9, 72.9, 1414.5], [118, 526.8, 68.9, 43.9], 765, 165],
    ['400 bee colonies, one core', [223.8, 0, 114.7, 770.2], [5.3, 0, 2.9, 0], 8, 0],
    ['400 bee colonies, 8 threads', [223.8, 0, 114.7, 770.2], [5.3, 0, 2.9, 17], 25, 0],
    ['Molecules (Lennard-Jones), one core', [5.2, 0, 62.1, 10.3], [5.1, 0, 16.3, 0], 21, 0]]
  $('run').innerHTML = runs.map((r, i) => `<option value="${i}">${r[0]}</option>`).join('')
  const run = () => {
    const [, kept, used, whole, sort] = runs[$('run').value], most = Math.max(...kept), pc = x => x / most * 100 + '%'
    $('bars').innerHTML = ['Archetypes', 'Relations', 'Buffers', 'Lists'].map((n, i) => `<div><b>${n}</b><small>${used[i] ? num(used[i]) : 'about 0'} of ${num(kept[i])} MiB</small></div>
      <div class="track"><i class="hatch" style="width: ${pc(kept[i])}"></i><i style="width: ${pc(used[i])}; background: var(--ram)"></i>${i === 1 && sort ? `<i style="width: ${pc(sort)}; background: var(--hot)"></i>` : ''}</div>`).join('')
    const total = kept.reduce((a, b) => a + b, 0)
    $('runsay').textContent = `${num(whole)} MiB in RAM of ${num(Math.round(total))} reserved.` + (sort ? ` Orange: ${sort} MiB of room for sorting.` : '') + ' Hatched: reserved, not written. The parts can add up to a little less than the whole, by pages no part could be given.'
  }
  $('run').onchange = run
  run()

  // Rows, the entity table and an id somebody holds.
  const MOST = 6
  let rows, table, free, held, next, say
  const start = () => { rows = []; table = []; free = []; held = null; next = 0; say = 'Four entities, each with a row and a line in the table.'; for (let i = 0; i < 4; i++) spawn(); say = 'Four entities, each with a row and a line in the table.'; draw() }
  const spawn = () => {
    if (rows.length === MOST) { say = `No room for another entity: the capacity is ${MOST}. A real program would stop here.`; return }
    const slot = free.length ? free.pop() : table.length, name = String.fromCharCode(65 + next++ % 26)
    if (!table[slot]) table[slot] = { gen: 0 }
    table[slot].row = rows.length
    rows.push({ name, slot })
    say = `${name} is written to row ${rows.length - 1}, with slot ${slot}, generation ${table[slot].gen}.`
  }
  const destroy = r => {
    const gone = rows[r], last = rows.pop()
    if (last !== gone) { rows[r] = last; table[last.slot].row = r }
    table[gone.slot].gen++; table[gone.slot].row = null; free.push(gone.slot)
    say = `${gone.name} is gone. ` + (last !== gone ? `${last.name} moved from row ${rows.length} to row ${r}. ` : 'It was the last row, so nothing moved. ') + `Slot ${gone.slot} is at generation ${table[gone.slot].gen} now.`
  }
  const draw = () => {
    $('simrows').innerHTML = Array.from({ length: MOST }, (_, r) => rows[r] ? `<button type="button" class="cell full" style="font: 500 14px/18px var(--mono); color: #fff; background: var(--ram)" data-row="${r}" aria-label="Destroy ${rows[r].name}, in row ${r}">${rows[r].name}</button>` : cell('free')).join('')
    $('simtable').innerHTML = Array.from({ length: MOST }, (_, s) => table[s] ? cell(`gen ${table[s].gen}<br>${table[s].row === null ? 'free' : 'row ' + table[s].row}`, table[s].row === null ? '' : 'dark') : cell('–')).join('')
    let more = ''
    if (held) {
      const t = table[held.slot], ok = t.gen === held.gen
      more = ` The id held is slot ${held.slot}, generation ${held.gen} (${held.name}): ` + (ok ? `it finds ${held.name} in row ${t.row}.` : `the table says ${t.gen}, so it finds nothing.`)
    }
    $('simsay').textContent = say + more
    $('hold').disabled = !rows.length
  }
  $('simrows').onclick = e => {
    const b = e.target.closest('[data-row]')
    if (!b) return
    destroy(+b.dataset.row); draw()
    const to = $('simrows').querySelector('button'); if (to) to.focus()
  }
  $('spawn').onclick = () => { spawn(); draw() }
  $('hold').onclick = () => { const r = rows[Math.min(1, rows.length - 1)]; held = { name: r.name, slot: r.slot, gen: table[r.slot].gen }; say = `Somebody keeps the id of ${r.name}. Destroy it, spawn another, and see what the id finds.`; draw() }
  $('again').onclick = start
  start()

  // What an id is made of (lib/Ent/World.cpp, the entity scheme).
  const kinds = ['Nothing moves or ends', 'Entities move', 'Entities are destroyed']
  let kind = 2
  const part = (bits, of, text, colour) => `<div style="flex: ${bits} 1 0; background: ${colour}; color: #fff; display: flex; align-items: center; justify-content: center; text-align: center; padding: 4px; font: 500 14px/18px var(--mono)">${text}</div>`
  const bits = () => {
    const slot = +$('most').value, room = 2 ** slot
    let html, text
    if (kind === 0) { html = part(1, 1, 'archetype and row', 'var(--ram)'); text = 'The id is the place itself: no table, nothing stored for it.' }
    else if (kind === 1) { html = part(1, 1, 'slot', 'var(--ink)'); text = 'Slots are never reused, so there is no generation. The table holds where each entity is.' }
    else {
      const wide = slot + 8 > 32, gen = wide ? Math.min(32, 64 - slot) : 32 - slot
      html = part(gen, 0, `generation<br>${gen} bits`, 'var(--hot)') + part(slot, 0, `slot<br>${slot} bits`, 'var(--ink)')
      text = `An id takes ${wide ? 64 : 32} bits. A slot can be reused ${num(2 ** gen)} times before a generation comes round again.`
    }
    $('bits').innerHTML = html
    $('bitsay').textContent = `Room for ${num(room)} entities. ${text}`
    document.querySelectorAll('#kinds button').forEach((b, k) => b.setAttribute('aria-pressed', k === kind))
  }
  kinds.forEach((k, i) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = k; b.onclick = () => { kind = i; bits() }; $('kinds').append(b) })
  $('most').oninput = bits
  bits()
}
