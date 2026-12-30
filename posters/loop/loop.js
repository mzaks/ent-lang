// The host of the topic "stages". Every stage was printed by the tools that
// build fly.ent (30 December 2026), and shortened to the loop itself.
(() => {
  const stages = [
   [
    "your loop",
    "system fly() {\n  for p: mut Place, s: Speed { p.x += s.dx + Wind.x }\n}\n\nsystem turn() {\n  for p: mut Place { if p.x > 100.0 { p.x -= 100.0 } }\n}",
    "Two systems, each with a loop. It says who and what, but not how."
   ],
   [
    "read",
    "ent.system @fly() {\n  ent.query (%arg0: !ent.ref<@Place, mut>, %arg1: !ent.ref<@Speed>) {\n    %0 = ent.get %arg1 \"dx\" : <@Speed> -> f32\n    %1 = ent.read @Wind \"x\" : f32\n    %2 = arith.addf %0, %1 : f32\n    %3 = ent.get %arg0 \"x\" : <@Place, mut> -> f32\n    %4 = arith.addf %3, %2 : f32\n    ent.set %arg0 \"x\", %4 : <@Place, mut>, f32\n  }\n}\nent.system @turn() {\n  ent.query (%arg0: !ent.ref<@Place, mut>) {\n    %0 = ent.get %arg0 \"x\" : <@Place, mut> -> f32\n    %cst = arith.constant 1.000000e+02 : f32\n    %1 = arith.cmpf ogt, %0, %cst : f32\n    scf.if %1 {\n      %cst_0 = arith.constant 1.000000e+02 : f32\n      %2 = ent.get %arg0 \"x\" : <@Place, mut> -> f32\n      %3 = arith.subf %2, %cst_0 : f32\n      ent.set %arg0 \"x\", %3 : <@Place, mut>, f32\n    }\n  }\n}",
    "The compiler’s first note of it. A loop is still a question here: everyone with a Place and a Speed. The names are still there."
   ],
   [
    "one kind each",
    "scf.for %arg1 = %c0 to %1 step %c1 {\n  %6 = memref.load %view_0[%arg1] : memref<1000000xf32>\n  %7 = arith.addf %6, %4 : f32\n  %8 = memref.load %view_1[%arg1] : memref<1000000xf32>\n  %9 = arith.addf %8, %7 : f32\n  memref.store %9, %view_1[%arg1] : memref<1000000xf32>\n}\n\nscf.for %arg1 = %c0 to %1 step %c1 {\n  %4 = memref.load %view_0[%arg1] : memref<1000000xf32>\n  %cst = arith.constant 1.000000e+02 : f32\n  %5 = arith.cmpf ogt, %4, %cst : f32\n  scf.if %5 {\n    %6 = memref.load %view_0[%arg1] : memref<1000000xf32>\n    %7 = arith.subf %6, %cst : f32\n    memref.store %7, %view_0[%arg1] : memref<1000000xf32>\n  }\n}",
    "The question is answered. These are the loops for the birds, one of fly and one of turn. The leaves have two more like them. A place is now row %arg1 of a column of a million numbers."
   ],
   [
    "joined",
    "scf.for %arg1 = %c0 to %3 step %c1 {\n  %8 = memref.load %view_0[%arg1] : memref<1000000xf32>\n  %9 = arith.addf %8, %4 : f32\n  %10 = memref.load %view_1[%arg1] : memref<1000000xf32>\n  %11 = arith.addf %10, %9 : f32\n  memref.store %11, %view_1[%arg1] : memref<1000000xf32>\n  %12 = memref.load %view_1[%arg1] : memref<1000000xf32>\n  %cst = arith.constant 1.000000e+02 : f32\n  %13 = arith.cmpf ogt, %12, %cst : f32\n  scf.if %13 {\n    %14 = memref.load %view_1[%arg1] : memref<1000000xf32>\n    %15 = arith.subf %14, %cst : f32\n    memref.store %15, %view_1[%arg1] : memref<1000000xf32>\n  }\n}",
    "Both in one loop. The wind, %4, was read before it."
   ],
   [
    "sixteen",
    "%wide.load41 = load <16 x float>, ptr %23\n%27 = fadd <16 x float> %broadcast.splat38, %wide.load41\n%wide.load45 = load <16 x float>, ptr %31\n%35 = fadd <16 x float> %wide.load45, %27\n%39 = fcmp ogt <16 x float> %35, splat (float 1.000000e+02)\n%43 = fadd <16 x float> %35, splat (float -1.000000e+02)\n%47 = select <16 x i1> %39, <16 x float> %43, <16 x float> %35\nstore <16 x float> %47, ptr %31",
    "Now LLVM has it. Each line works on sixteen numbers. The if has become a mask, a yes or no for each."
   ],
   [
    "the processor",
    "vaddps  zmm8, zmm7, zmmword ptr [rbx + 4*rsi + 0x7a1f80]\nvaddps  zmm8, zmm8, zmmword ptr [rbx + 4*rsi + 0x500]\nvcmpltps  k1, zmm4, zmm8\nvaddps  zmm8 {k1}, zmm8, zmm5\nvmovups  zmmword ptr [rbx + 4*rsi + 0x500], zmm8",
    "And this is what runs. Add the speed and the wind, add the place, compare, take 100 from those in the mask k1, put them back. In the program each of these lines follows three times more, for the next 48 things."
   ]
  ];
  const at = id => document.getElementById(id);
  const row = at('stage');
  const buttons = stages.map(([name], i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = `${i + 1} ${name}`;
    b.onclick = () => show(i);
    row.append(b);
    return b;
  });
  let now = 0;
  const show = i => {
    now = i;
    buttons.forEach((b, k) => b.setAttribute('aria-pressed', String(k === i)));
    at('text').textContent = stages[i][1];
    at('says').textContent = stages[i][2];
    at('next').disabled = i === stages.length - 1;
  };
  at('next').onclick = () => show(Math.min(now + 1, stages.length - 1));
  show(0);
})();
