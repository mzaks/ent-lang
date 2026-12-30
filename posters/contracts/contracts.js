// A small model of harbour.ent and rules.ent (tools/pages/posters/contracts):
// what a day does, five things nobody should do, and what each rule sees.
const ship = (n, room) => ({ n, crates: 0, room, captain: true, trip: -1, berth: n });
const fresh = () => ({ day: 0, quay: 20, came: 20, before: 20, ships: [ship(1, 3), ship(2, 4), ship(3, 5)], changed: [], added: [], left: [] });
function day(w) {
  for (const s of w.ships) if (s.trip < 0 && s.crates < s.room && w.quay > 0) { s.crates++; w.quay--; w.changed.push(s); }
  for (const s of w.ships) if (s.trip < 0 && s.captain && s.crates === s.room) { s.trip = 0; w.added.push(s); }
  for (const s of w.ships) if (s.trip >= 0) s.trip++;
  w.day++;
}
// Each gives what it did, or why it cannot be done now.
const slips = {
  room: ['Two crates too many', w => { const s = w.ships.find(s => s.trip >= 0) || w.ships[0]; if (w.quay < 2) return 'The quay has too few crates left.'; s.crates = s.crates + 2; w.quay -= 2; w.changed.push(s); return `Two crates from the quay went to ship ${s.n}.`; }],
  lost: ['A crate into the sea', w => { const s = w.ships.find(s => s.crates > 0); if (!s) return 'No ship has a crate yet.'; s.crates--; w.changed.push(s); return `Ship ${s.n} lost a crate.`; }],
  captain: ['The captain goes', w => { const s = w.ships.find(s => s.trip >= 0 && s.captain); if (!s) return 'No ship with a captain is at sea.'; s.captain = false; w.left.push(s); return `The captain of ship ${s.n} went, in the middle of the sea.`; }],
  berth: ['Two ships, one berth', w => { if (w.ships[1].berth === w.ships[0].berth) return 'They already share one.'; w.ships[1].berth = w.ships[0].berth; return 'Ship 2 went into the berth of ship 1.'; }],
  came: ['Change the books', w => { w.came--; w.quay--; return 'One crate was taken away, and struck from the books as well.'; }],
};
// What each rule looked at, and whether it found something.
function rules(w, only, forgot) {
  const met = only ? [...new Set(w.changed)] : w.ships;
  const sea = (only ? [...new Set(forgot ? w.added : [...w.added, ...w.left])] : w.ships).filter(s => s.trip >= 0);
  const aboard = w.ships.reduce((a, s) => a + s.crates, 0);
  const seen = [
    ['room enough *', `${met.length} ships`, met.some(s => s.crates > s.room), w.ships.some(s => s.crates > s.room)],
    ['someone steers *', `${sea.length} on a trip`, sea.some(s => !s.captain), w.ships.some(s => s.trip >= 0 && !s.captain)],
    ['none owed', 'the quay', w.quay < 0],
    ['one to a berth', '3 berths', [1, 2, 3].some(b => w.ships.filter(s => s.berth === b).length > 1)],
    ['none lost', 'the quay and 3 ships', w.quay + aboard !== w.came],
    ['only more', 'the books', w.came < w.before],
  ].map(([name, looked, bad, really = bad]) => ({ name, looked, bad, really }));
  w.before = w.came;
  w.changed = []; w.added = []; w.left = [];
  return seen;
}
if (typeof document !== 'undefined') {
  const at = id => document.getElementById(id);
  let w, last, said;
  const crates = (n, room) => Array.from({ length: Math.max(n, room) }, (_, i) => `<b class="c${i < n ? '' : ' f'}"></b>`).join('');
  const show = () => {
    at('scene').innerHTML = `<div><strong>Day ${w.day}.</strong> On the quay: ${w.quay}. Came in all: ${w.came}.</div>` + w.ships.map(s =>
      `<div>Ship ${s.n} ${crates(s.crates, s.room)} ${s.crates} of ${s.room}, ${s.captain ? 'with a captain' : 'no captain'}, ${s.trip >= 0 ? `on a trip, ${s.trip === 1 ? '1 day' : s.trip + ' days'}, ` : ''}berth ${s.berth}</div>`).join('');
    at('rules').innerHTML = '<tr><th>rule</th><th>looked at</th><th></th></tr>' + last.map(r => `<tr><td>${r.name}</td><td>${r.looked}</td><td${r.bad || r.really ? ' class="bad"' : ''}>${r.bad ? 'does not hold' : r.really ? 'broken, not seen now' : 'holds'}</td></tr>`).join('');
    at('says').textContent = said;
    at('forgot').disabled = !at('only').checked;
  };
  const look = text => { last = rules(w, at('only').checked, at('forgot').checked); said = text; show(); };
  const anew = () => { w = fresh(); for (let i = 0; i < 3; i++) { day(w); if (i < 2) rules(w); } look('Three days have passed, and ship 1 is on its trip.'); };
  for (const [name, [label, does]] of Object.entries(slips)) {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = label; b.dataset.slip = name;
    b.onclick = () => look(does(w));
    at('slips').append(b);
  }
  at('day').onclick = () => { day(w); look('A day has passed.'); };
  at('anew').onclick = anew;
  for (const id of ['only', 'forgot']) at(id).onchange = anew;
  anew();
}
if (typeof module !== 'undefined') module.exports = { fresh, day, slips, rules };
