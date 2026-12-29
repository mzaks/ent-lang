// The host of the topics "who" and "far". What it shows was said by the
// compiler: each of the 24 pairs is a program that was built, and so are
// the four steps of the shop (29 December 2026).
(() => {
  const at = id => document.getElementById(id);
  // Who calls whom: why not ("" where it may), and the lines that try it.
  const pairs = {
     "main schedule": [
      "",
      "main { day() }"
     ],
     "main system": [
      "'count' is a system, and 'main' runs schedules; declare one before it that runs the system: 'schedule frame() { count() }'",
      "main { count() }"
     ],
     "main proc": [
      "unknown schedule 'say'; 'main' runs schedules, declared before it",
      "main { say(10) }"
     ],
     "main fn": [
      "unknown schedule 'tax'; 'main' runs schedules, declared before it",
      "main { tax(10) }"
     ],
     "world schedule": [
      "unknown name 'day'",
      "world { day() }"
     ],
     "world system": [
      "unknown name 'count'",
      "world { count() }"
     ],
     "world proc": [
      "",
      "world { say(10) }"
     ],
     "world fn": [
      "",
      "world { Total = tax(10) }"
     ],
     "schedule schedule": [
      "",
      "schedule two() { day() }"
     ],
     "schedule system": [
      "",
      "schedule two() { count() }"
     ],
     "schedule proc": [
      "unknown system 'say'; declare systems before the schedules that run them",
      "schedule two() { say(10) }"
     ],
     "schedule fn": [
      "unknown system 'tax'; declare systems before the schedules that run them",
      "schedule two() { tax(10) }"
     ],
     "system schedule": [
      "unknown name 'day'",
      "system two() { day() }",
      "schedule all() { two() }"
     ],
     "system system": [
      "unknown name 'count'",
      "system two() { count() }",
      "schedule all() { two() }"
     ],
     "system proc": [
      "",
      "system two() { say(10) }",
      "schedule all() { two() }"
     ],
     "system fn": [
      "",
      "system two() { Total = tax(10) }",
      "schedule all() { two() }"
     ],
     "proc schedule": [
      "unknown name 'day'",
      "proc two(price: i32) { day() }"
     ],
     "proc system": [
      "unknown name 'count'",
      "proc two(price: i32) { count() }"
     ],
     "proc proc": [
      "",
      "proc two(price: i32) { say(10) }"
     ],
     "proc fn": [
      "",
      "proc two(price: i32) { let a = tax(10)  say(a) }"
     ],
     "fn schedule": [
      "unknown function 'day'; declare it before with 'fn', or one implemented in C with 'extern fn' or 'extern proc' (min, max, len, mul_wide, sqrt, fma, bits_of, float_of and hash_of are built in)",
      "fn two(price: i32) -> i32 { day()  price }"
     ],
     "fn system": [
      "unknown function 'count'; declare it before with 'fn', or one implemented in C with 'extern fn' or 'extern proc' (min, max, len, mul_wide, sqrt, fma, bits_of, float_of and hash_of are built in)",
      "fn two(price: i32) -> i32 { count()  price }"
     ],
     "fn proc": [
      "'say' is a proc: it acts, and a fn only computes",
      "fn two(price: i32) -> i32 { say(10)  price }"
     ],
     "fn fn": [
      "",
      "fn two(price: i32) -> i32 { let a = tax(10)  a }"
     ]
    };
  const steps = [
    ["fn", "fn", "fn", "discount writes a line. The compiler says: 'put' is a proc: it acts, and a fn only computes"],
    ["proc", "fn", "fn", "Now discount is a proc. The compiler says: 'discount' is a proc: it acts, and a fn only computes"],
    ["proc", "proc", "fn", "Now cost is one as well. The compiler says: 'cost' is a proc: it acts, and a fn only computes"],
    ["proc", "proc", "proc", "Now it is built. The system pay is as it was, and so is the schedule."],
  ];
  let step = 0;
  function show() {
    const [d, c, t, says] = steps[step];
    at("code").textContent = `${d} discount(sum: i32) -> i32 {
  if sum > 100 { put("a discount for {sum}") }
  if sum > 100 { sum / 10 } else { 0 }
}
${c} cost(price: i32, count: i32) -> i32 {
  let sum = price * count
  sum - discount(sum)
}
${t} total(price: i32, count: i32) -> i32 {
  cost(price, count) + 5
}
system pay() {
  for o: mut Order { o.total = total(o.price, o.count) }
}`;
    at("said").textContent = says;
    at("mend").textContent = step < 3 ? "Do what it says" : "Once more";
  }
  document.addEventListener("click", e => {
    if (e.target.id == "mend") { step = (step + 1) % 4; show(); }
    const pair = e.target.dataset?.pair;
    if (!pair) return;
    const [why, ...lines] = pairs[pair], [a, b] = pair.split(" ");
    for (const other of document.querySelectorAll("[data-pair]")) other.setAttribute("aria-pressed", other == e.target);
    at("tried").textContent = lines.join("\n");
    at("answer").textContent = why ? `No. The compiler says: ${why}` : `Yes, ${a == "main" || a == "world" ? a : "a " + a} may call a ${b}.`;
  });
})();
