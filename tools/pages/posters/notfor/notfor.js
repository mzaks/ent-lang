// The host of the topic "ask": six questions, and what this page says to
// the answers.
(() => {
  const box = document.getElementById('asks');
  const ask = [
    ['Are there many things of the same kind in it?', 1, 'If there is one thing, or a few, there is little for ent-lang to do.'],
    ['Do they change again and again, step by step?', 1, 'A job that is done once is quicker written in Python.'],
    ['Is it mostly calls to libraries that exist already?', 0, 'If most of it is in libraries, stay in the language they are made for.'],
    ['Must others add new kinds of things to the finished program?', 0, 'New kinds of things cannot be added to a finished program.'],
    ['Must it run for years without being touched?', 0, 'The language is still too young for that.'],
    ['Should it give the same result each time, also on many cores?', 1, '']
  ];
  const given = ask.map(() => null);
  const out = document.createElement('output');
  out.setAttribute('aria-live', 'polite');
  const show = () => {
    const open = given.filter(g => g === null).length;
    if (open) { out.textContent = open === ask.length ? 'Think of a program you want to write.' : `${open} to go.`; return; }
    const against = ask.filter((q, i) => given[i] !== q[1] && q[2]).map(q => q[2]);
    out.textContent = against.length ? 'Better take something else, or only a part of it. ' + against.join(' ')
      : given[5] === 1 ? 'That is what ent-lang is made for. Try it.' : 'That fits. Try it.';
  };
  ask.forEach(([text], i) => {
    const row = document.createElement('div');
    row.className = 'row';
    const label = document.createElement('span');
    label.textContent = text;
    label.style.flex = '1 1 300px';
    row.append(label);
    const both = [['yes', 1], ['no', 0]].map(([t, v]) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = t;
      b.setAttribute('aria-label', `${text} ${t}`);
      b.setAttribute('aria-pressed', 'false');
      b.onclick = () => {
        given[i] = v;
        both.forEach(x => x.setAttribute('aria-pressed', String(x === b)));
        show();
      };
      row.append(b);
      return b;
    });
    box.append(row);
  });
  box.append(out);
  show();
})();
