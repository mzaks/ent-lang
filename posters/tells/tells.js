// The host of the topics "write", "whole" and "order". Every message in it
// was printed by `ent check` (30 December 2026): one for each state of the
// program that is mended, and one for each loop.
(() => {
  const at = id => document.getElementById(id);
  const steps = [
  [
    "component Sheep { x: f32, hunger: i32 } capacity 100\ncomponent Friend { who: entity } capacity 100\ncomponent Wool { long: i32 } capacity 100\nunique Farm { day: i32, sum: i32 }\n\nworld { for i in 0..3 { spawn { Sheep { x: i as f32, hunger: i }, Wool { long: 1 } } } }\n\nsystem graze() {\n  Farm.day += 1\n  for s: Sheep { s.hungr += 1 }\n}\nsystem tell() { for s: Sheep { put(\"a sheep, hunger {s.hunger}\") } }\nschedule day() { graz() tell() }\nmain { loop { day() } until Farm.day == 2 }\n",
    "sheep.ent:10:20: error: component 'Sheep' has no field 'hungr'\n  for s: Sheep { s.hungr += 1 }\n                   ^~~~~\nhelp: Replace 'hungr' with 'hunger'\nsheep.ent:12:32: error: unknown name 'put'\nsystem tell() { for s: Sheep { put(\"a sheep, hunger {s.hunger}\") } }\n                               ^~~\nhelp: Import 'console' for 'put'\nsheep.ent:13:18: error: unknown system 'graz'; declare systems before the schedules that run them\nschedule day() { graz() tell() }\n                 ^~~~\nhelp: Replace 'graz' with 'graze'"
  ],
  [
    "component Sheep { x: f32, hunger: i32 } capacity 100\ncomponent Friend { who: entity } capacity 100\ncomponent Wool { long: i32 } capacity 100\nunique Farm { day: i32, sum: i32 }\n\nworld { for i in 0..3 { spawn { Sheep { x: i as f32, hunger: i }, Wool { long: 1 } } } }\n\nsystem graze() {\n  Farm.day += 1\n  for s: Sheep { s.hunger += 1 }\n}\nsystem tell() { for s: Sheep { put(\"a sheep, hunger {s.hunger}\") } }\nschedule day() { graz() tell() }\nmain { loop { day() } until Farm.day == 2 }\n",
    "sheep.ent:10:18: error: 's' is not 'mut': bind it as 's: mut Sheep' to write it\n  for s: Sheep { s.hunger += 1 }\n                 ^\nhelp: Make 's' mutable\nsheep.ent:12:32: error: unknown name 'put'\nsystem tell() { for s: Sheep { put(\"a sheep, hunger {s.hunger}\") } }\n                               ^~~\nhelp: Import 'console' for 'put'\nsheep.ent:13:18: error: unknown system 'graz'; declare systems before the schedules that run them\nschedule day() { graz() tell() }\n                 ^~~~\nhelp: Replace 'graz' with 'graze'"
  ],
  [
    "component Sheep { x: f32, hunger: i32 } capacity 100\ncomponent Friend { who: entity } capacity 100\ncomponent Wool { long: i32 } capacity 100\nunique Farm { day: i32, sum: i32 }\n\nworld { for i in 0..3 { spawn { Sheep { x: i as f32, hunger: i }, Wool { long: 1 } } } }\n\nsystem graze() {\n  Farm.day += 1\n  for s: mut Sheep { s.hunger += 1 }\n}\nsystem tell() { for s: Sheep { put(\"a sheep, hunger {s.hunger}\") } }\nschedule day() { graz() tell() }\nmain { loop { day() } until Farm.day == 2 }\n",
    "sheep.ent:12:32: error: unknown name 'put'\nsystem tell() { for s: Sheep { put(\"a sheep, hunger {s.hunger}\") } }\n                               ^~~\nhelp: Import 'console' for 'put'\nsheep.ent:13:18: error: unknown system 'graz'; declare systems before the schedules that run them\nschedule day() { graz() tell() }\n                 ^~~~\nhelp: Replace 'graz' with 'graze'"
  ],
  [
    "import console\ncomponent Sheep { x: f32, hunger: i32 } capacity 100\ncomponent Friend { who: entity } capacity 100\ncomponent Wool { long: i32 } capacity 100\nunique Farm { day: i32, sum: i32 }\n\nworld { for i in 0..3 { spawn { Sheep { x: i as f32, hunger: i }, Wool { long: 1 } } } }\n\nsystem graze() {\n  Farm.day += 1\n  for s: mut Sheep { s.hunger += 1 }\n}\nsystem tell() { for s: Sheep { put(\"a sheep, hunger {s.hunger}\") } }\nschedule day() { graz() tell() }\nmain { loop { day() } until Farm.day == 2 }\n",
    "sheep.ent:14:18: error: unknown system 'graz'; declare systems before the schedules that run them\nschedule day() { graz() tell() }\n                 ^~~~\nhelp: Replace 'graz' with 'graze'"
  ],
  [
    "import console\ncomponent Sheep { x: f32, hunger: i32 } capacity 100\ncomponent Friend { who: entity } capacity 100\ncomponent Wool { long: i32 } capacity 100\nunique Farm { day: i32, sum: i32 }\n\nworld { for i in 0..3 { spawn { Sheep { x: i as f32, hunger: i }, Wool { long: 1 } } } }\n\nsystem graze() {\n  Farm.day += 1\n  for s: mut Sheep { s.hunger += 1 }\n}\nsystem tell() { for s: Sheep { put(\"a sheep, hunger {s.hunger}\") } }\nschedule day() { graze() tell() }\nmain { loop { day() } until Farm.day == 2 }\n",
    ""
  ]
];
  const cases = {
  "removed": [
    "system graze() {\n  Farm.day += 1\n  for s: mut Sheep on removed Wool { s.hunger += 1 }\n}",
    "sheep.ent:12:7: warning: reacts to removed @Wool, but no system removes it; this trigger never fires\n  for s: mut Sheep on removed Wool { s.hunger += 1 }\n      ^"
  ],
  "changed": [
    "system graze() {\n  Farm.day += 1\n  for s: mut Sheep, w: Wool on changed Wool { s.hunger += w.long }\n}",
    "sheep.ent:12:7: warning: reacts to changed @Wool, but no system writes it; this trigger fires only for entities spawned with it or gaining it\n  for s: mut Sheep, w: Wool on changed Wool { s.hunger += w.long }\n      ^"
  ],
  "friend": [
    "system graze() {\n  Farm.day += 1\n  for s: mut Sheep, f: Friend { s.hunger += 1 }\n}",
    "sheep.ent:12:7: warning: matches no archetype; the query is removed\n  for s: mut Sheep, f: Friend { s.hunger += 1 }\n      ^"
  ],
  "self": [
    "system graze() {\n  Farm.day += 1\n  for s: mut Sheep on changed Sheep { s.hunger += 1 }\n}",
    "sheep.ent:12:7: warning: reacts to changed @Sheep, which it causes itself: every run collects the entities it changed for the next run. Consider a system that runs every frame, splitting this one, or a marker component\n  for s: mut Sheep on changed Sheep { s.hunger += 1 }\n      ^\nsheep.ent:12:39: note: causes changed @Sheep"
  ],
  "last": [
    "system graze() {\n  Farm.day += 1\n  for s: Sheep, f: Friend { Sheep(f.who).hunger = s.hunger }\n}",
    "sheep.ent:12:29: error: another entity's field can only be combined into ('+=', '-=', 'min=', 'max='): which write lands last would depend on the order\n  for s: Sheep, f: Friend { Sheep(f.who).hunger = s.hunger }\n                            ^~~~~"
  ],
  "some": [
    "system graze() {\n  Farm.day += 1\n  for s: mut Sheep { for o: Sheep { if o.x < s.x { s.hunger += o.hunger } } }\n}",
    "sheep.ent:12:26: error: this 'for' reads 'hunger' of 'Sheep' of other entities, which the 'for' around sets of its own: some would be set already and some not. Bind it 'old' ('name: old Sheep') to read what it was before that 'for' started (a copy is kept for it), or set another field and copy it over after\n  for s: mut Sheep { for o: Sheep { if o.x < s.x { s.hunger += o.hunger } } }\n                         ^\nsheep.ent:12:52: note: set here"
  ],
  "outer": [
    "system graze() {\n  Farm.day += 1\n  var most = 0\n  for s: Sheep { most = max(most, s.hunger) }\n}",
    "sheep.ent:13:18: error: 'most' is a var from outside the 'for': every entity would assign it. Accumulate into a unique ('+=', '-=', 'min=', 'max=') instead\n  for s: Sheep { most = max(most, s.hunger) }\n                 ^~~~"
  ]
};
  let step = 0;
  const show = () => {
    const [code, said] = steps[step];
    at('code').textContent = code;
    at('said').textContent = said || 'Nothing. The program is right.';
    at('mend').disabled = step === steps.length - 1;
    at('count').textContent = step ? `${step} of ${steps.length - 1} mended` : '';
  };
  at('mend').onclick = () => { step += 1; show(); };
  at('again').onclick = () => { step = 0; show(); };
  show();
  for (const host of document.querySelectorAll('[data-host]')) {
    const buttons = [...host.querySelectorAll('[data-case]')];
    const pick = button => {
      const [code, said] = cases[button.dataset.case];
      for (const b of buttons) b.setAttribute('aria-pressed', b === button);
      host.querySelector('[data-code]').textContent = code;
      host.querySelector('[data-said]').textContent = said;
    };
    for (const b of buttons) b.onclick = () => pick(b);
    pick(buttons[0]);
  }
})();
