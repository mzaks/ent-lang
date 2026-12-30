#ifndef ENT_PASSES
#define ENT_PASSES

include "mlir/Pass/PassBase.td"

def EntLowerToLoops : Pass<"ent-lower-to-loops", "ModuleOp"> {
  let summary = "Lower systems and schedules to functions over column arrays";
  let description = [{
    Replaces the ECS program by plain functions over the world's storage.

    The world is one arena whose layout is fixed at compile time from the
    archetypes' components and capacities (see `WorldLayout`): one i64
    entity count per archetype, then one column per field at a static
    offset. Every lowered system and schedule takes its own parameters
    followed by the arena (`memref<Nxi8>`), and reads columns through
    statically shaped `memref.view`s. `ent-translate --ent-to-c-header`
    emits the matching C API for hosts.

    - `ent.system` becomes a private `func.func`. Each `ent.query` becomes
      one loop over every archetype that contains all of the query's
      components; `ent.get` and `ent.set` become `memref.load` and
      `memref.store` on the matched archetype's column.
    - With `parallel-entities`, a query whose body only computes and
      touches its own entity may become an `scf.parallel`, ready for
      `--convert-scf-to-openmp`. An archetype whose capacity is below
      `parallel-min-entities` always gets a sequential loop; otherwise the
      count is checked at run time and the parallel loop runs only from
      that many entities on. Whole numbers accumulated into a resource
      that the query reads nowhere are the parallel loop's reductions. A
      query that sends from a loop of its body gets a parallel loop over
      256 slices of its rows, each one after another, and calls of
      `ent_sends_put` (devices/sends.c) for what it sends. Edges
      connected in a loop of the body or in `ent.edges` go the same way,
      in any loop.
    - With `fuse-systems`, every maximal sequence of runs of systems
      without other effects is inlined into the schedule as one loop per
      archetype, holding every matching query body in program order.
      Stages are dissolved first; unused system functions remain for
      `--symbol-dce`.
    - `ent.schedule` becomes a public `func.func` with
      `llvm.emit_c_interface`; each `ent.run` becomes a `func.call`.
    - `ent.stage` is dissolved into its calls, or, with
      `parallel-stages`, a stage of two or more runs becomes an
      `omp.parallel` region with one `omp.section` per run.
    - With `gpu`, the queries of `gpu` systems are for the GPU
      (docs/gpu.md): each becomes an `scf.parallel` whatever its count,
      tiled by 256 and mapped to blocks and threads, for
      `--convert-parallel-loops-to-gpu`, over the GPU's copy of the
      world (`ent_gpu_arena`); fusion keeps them apart from the CPU's
      loops. What a run touches of the pieces both keep is copied to
      where it runs before it (`ent_gpu_to_device`, `ent_gpu_to_host`),
      what it writes is newer there after it (`ent_gpu_wrote`), and a
      schedule waits for the GPU when it ends (devices/gpu.c).
    - Components and archetypes are erased.
  }];
  let options = [
    Option<"parallelStages", "parallel-stages", "bool", /*default=*/"false",
           "Run the systems of a stage in parallel with OpenMP sections">,
    Option<"parallelEntities", "parallel-entities", "bool",
           /*default=*/"false",
           "Emit entity loops as scf.parallel where the body is entity-local">,
    Option<"parallelMinEntities", "parallel-min-entities", "int64_t",
           /*default=*/"1000000",
           "Entity count from which a parallel entity loop runs; on an M4 "
           "Max with default libomp the fused example pays off between 1e5 "
           "and 1e6 entities">,
    Option<"parallelMinEvents", "parallel-min-events", "int64_t",
           /*default=*/"16384",
           "Pending event-log entries from which a reactive query walks its "
           "logs' segments in parallel (with parallel-entities). Values sent "
           "from loops of a query's body may be combined in parallel, by "
           "groups of their targets, from as many on, where that has taken "
           "less (first from eight times as many); edges connected there are "
           "added in parallel from a sixteenth as many">,
    Option<"parallelMinLevel", "parallel-min-level", "int64_t",
           /*default=*/"32768",
           "Entities of one depth of a sorted tree from which a cascading "
           "query visits the depth in parallel (with parallel-entities)">,
    Option<"fuseSystems", "fuse-systems", "bool", /*default=*/"false",
           "Inline the systems of each schedule and fuse their queries into "
           "one loop per archetype">,
    Option<"directApplies", "direct-applies", "bool", /*default=*/"true",
           "Combine an apply whose field nothing else in its query touches "
           "as the loop visits the entities, where the loop never runs in "
           "parallel, instead of buffering it until the query ends (same "
           "result)">,
    Option<"gpu", "gpu", "bool", /*default=*/"false",
           "Run the queries of `gpu` systems on the GPU: as mapped "
           "scf.parallel loops, with the CPU waiting for them where it "
           "needs what they touch">,
    Option<"ranks", "ranks", "bool", /*default=*/"false",
           "Build for many ranks (MPI processes, devices/ranks.c): MPI "
           "started and ended around main, and what a device (an extern "
           "proc) does done by rank 0, what it gives back given every "
           "rank">,
    Option<"partitions", "partitions", "int64_t", /*default=*/"0",
           "With ranks: build for so many partitions (one per rank), each "
           "with rows of its own of the declared distributed archetypes, "
           "into which entities are spawned (placement at spawn); 0 for the "
           "setup run whole by every rank and placement where main's first "
           "loop starts">,
    Option<"explain", "explain", "bool", /*default=*/"false",
           "Emit remarks on lowering decisions, such as reactive queries "
           "that scan every entity instead of walking event logs">,
    Option<"explainStateAccess", "explain-state-access", "bool",
           /*default=*/"false",
           "Emit a remark for each state and access op (ent.sa) where it "
           "is lowered: how it was resolved, and the facts it was "
           "resolved from">,
    Option<"ownThreads", "own-threads", "bool", /*default=*/"false",
           "The program's threads are devices/threads.c's (ent build "
           "--threads=ent): a loop that runs on many threads only from so "
           "many entities on asks it, where there are so many, whether to "
           "(ent_loop_many), and runs as the plain loop otherwise">,
    Option<"atomicSends", "atomic-sends", "bool", /*default=*/"false",
           "For measuring what the order of sends costs, never for "
           "programs: what a query sends or accumulates, where nothing else "
           "in it touches the field, is combined atomically where it is sent "
           "(fractions added in whatever order threads come), not in the "
           "order of the rows at its end; no events, no trees ordered by it. "
           "Not the same bytes on another number of threads">,
    Option<"tune", "tune", "std::string", /*default=*/"\"\"",
           "A JSON file of choices for loops over entities, by their sites "
           "(`tools/ent build --tune`, from a trace): whether each runs on "
           "many threads, and whether it deals its pieces out as threads "
           "are free (`schedule`), in place of the rules that guess them">,
  ];
  let dependentDialects = ["::mlir::arith::ArithDialect",
                           "::mlir::cf::ControlFlowDialect",
                           "::mlir::func::FuncDialect",
                           "::mlir::gpu::GPUDialect",
                           "::mlir::LLVM::LLVMDialect",
                           "::mlir::memref::MemRefDialect",
                           "::mlir::NVVM::NVVMDialect",
                           "::mlir::omp::OpenMPDialect",
                           "::mlir::scf::SCFDialect",
                           "::mlir::vector::VectorDialect",
  ];
}

def EntInferArchetypes : Pass<"ent-infer-archetypes", "ModuleOp"> {
  let summary = "Derive the archetypes that spawns by components need";
  let description = [{
    Gives every `ent.spawn (@A, @B)(...)` an archetype and adds the
    archetypes this needs, marked `inferred` (see `inferArchetypes`): one per
    distinct set of spawned components, holding as optional the components
    adds and removes reach, sized by the smallest capacity among its
    required components. For a component declared `apart` it adds the
    archetypes entities move to as they are given it and lose it. The
    other passes and `ent-translate` run it
    themselves; on its own it shows what they infer.
  }];
}

def EntGpuKernelNames : Pass<"ent-gpu-kernel-names", "ModuleOp"> {
  let summary = "Name kernels as PTX takes names";
  let description = [{
    `--gpu-kernel-outlining` names a kernel after the function it comes
    from, which for a system of a module is `module.system`; PTX takes no
    `.` in a name, so the driver refuses the kernels. This replaces each
    `.` of a kernel's name by `_`, in the kernel and its launches. Run it
    after the outlining.

    It also makes each `math.sqrt` of a kernel NVVM's own root rounded to
    the nearest (`llvm.nvvm.sqrt.rn.f` and `.d`): the lowering to NVVM
    would call libdevice, whose f32 root is an approximate one unless the
    module asks otherwise. So a root rounds as on the CPU. Each
    `math.fma` becomes LLVM's own (`fma.rn`), not a call of libdevice's.
  }];
  let dependentDialects = ["::mlir::gpu::GPUDialect",
                           "::mlir::LLVM::LLVMDialect"];
}

def EntOmpNowait : Pass<"ent-omp-nowait"> {
  let summary = "Drop the barrier after a parallel region's last loop";
  let description = [{
    A work-sharing loop (`omp.wsloop`) or `omp.sections` ends with a
    barrier unless it is `nowait`; so does every `omp.parallel` region.
    `--convert-scf-to-openmp` turns an `scf.parallel` into a parallel
    region holding nothing but a work-sharing loop, which then waits at two
    barriers back to back, where clang emits one for `parallel for`. With
    the OpenMP runtime's defaults, where waiting threads sleep, the second
    barrier costs about as much as the fork itself (see bench/RESULTS.md).

    This pass marks a work-sharing loop or sections construct `nowait`
    when it is the last op of its parallel region, since the region's own
    barrier follows. Constructs with reductions or private values are left
    alone. Run it after `--convert-scf-to-openmp`.

    It also takes the body of a parallel loop out of the
    `memref.alloca_scope` that conversion puts it in, where the body puts
    nothing on the stack: a body with loops of its own cannot stay in a
    scope when those become blocks, and the canonicalizer keeps the scope
    wherever the body calls a function.

    And a work-sharing loop over at most 1024 pieces (a constant count:
    a query's slices) whose body has a loop inside a loop (rows with loops
    of their own, whose time differs from piece to piece) is scheduled
    `dynamic`, a piece at a time to whichever thread is free, instead of
    fixed shares; other loops keep fixed shares, and with them each
    thread's rows in its cache. On a thread for each core of two speeds
    (4 fast, 8 slow): the epidemic at a million people 12.7 -> 10.9 ms a
    day, the LJ melt of half lists 0.203 -> 0.196 s.
  }];
  let dependentDialects = ["::mlir::omp::OpenMPDialect"];
}

def EntStops : Pass<"ent-stops", "ModuleOp"> {
  let summary = "Say why the program stops where a check fails";
  let description = [{
    A check the lowering makes (`cf.assert`: no room for another row, a
    hash index without slots enough, ...) becomes, through
    `--convert-to-llvm`, a `puts` of its message and an `abort`: the
    message goes to stdout, where a pipe or a file keeps it in a buffer
    that `abort` throws away, so the program stopped without a word
    (status 134, or 250 seen as a byte). This pass calls `ent_stop`
    (devices/memory.c) before each, on the CPU, where the check fails:
    it writes out what the program wrote, says `ent: ` and the message on
    stderr and exits with 3, as the program's other stops do (a unique
    index's duplicate). The assert stays, after it, not reached.

    Run it before `--convert-scf-to-cf`.
  }];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect",
                           "::mlir::scf::SCFDialect",
                           "::mlir::arith::ArithDialect"];
}

def EntTrace : Pass<"ent-trace", "ModuleOp"> {
  let summary = "Time systems, schedules, sorts and parallel loops as they run";
  let description = [{
    For `ent build --trace`: calls devices/trace.c, which keeps what was
    timed on each thread and, when the program ends, writes it as a trace
    (Chrome's JSON, for ui.perfetto.dev) and says where the time went.

    - A function lowered from a system or a schedule, or the sort of a
      relation (`ent.trace` on it), is timed from its start to each
      return: `ent_trace_begin` and `ent_trace_end` with its site.
    - An `omp.parallel` region is timed where it is entered and left
      (`ent_trace_loop_begin`, `ent_trace_loop_end`), and inside it each
      thread's own time, from its start to the region's end
      (`ent_trace_now`, `ent_trace_work`): so how long the threads worked
      of the time the loop took, at two calls a thread.
    - `main` starts the trace and names each site (`ent_trace_name`): the
      function, and the .ent file and line of the region; and the
      archetypes (`ent_trace_archetypes`, of `ent.archetypes` on the
      module, which ent-lower-to-loops leaves).
    - Where a schedule that `main` runs returns, how many entities each
      archetype has (`ent_trace_entities`: the counts at the start of the
      world).

    Run it after `--ent-omp-nowait`, before `--convert-scf-to-cf`.
  }];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect",
                           "::mlir::func::FuncDialect",
                           "::mlir::memref::MemRefDialect",
                           "::mlir::arith::ArithDialect"];
}

def EntLoopChecks : Pass<"ent-loop-checks", "ModuleOp"> {
  let summary = "Check once before a loop what its reads and appends "
                "would check each turn";
  let description = [{
    Changes to the loops `--ent-lower-to-loops` makes, which change
    nothing in what a program does:

    - A read of a buffer's row checks the row against the count (a row
      past it reads nought). Where the row is the counter of a loop from
      zero to below that count (`for i in 0..len(B) { B[i] }`), and
      nothing in the loop changes the count, the check is `true`.
    - Each `+=` checks that the buffer has room for a row more: an early
      way out of the loop, which LLVM does not vectorise. And a read's
      row picked by `select` is not an address LLVM can follow. So a
      counted loop (a `for`, also one with a `break`) is made two. Before
      it: whether there is room for its turns times the rows a turn
      appends at most, and whether the rows it reads, made of its
      counter, counters of loops inside it and values from before it by
      `+`, `-` and `*`, are within their counts by their ranges. Where so,
      a copy of the loop without those checks, its counts appended to
      kept in values of the function's own (so in registers); where not,
      the loop as it was. So a program out of room still stops at the row
      it would have. The loops so made two are the innermost with such
      checks that do not take a constant number of turns.

    Run it after `--ent-lower-to-loops`, before `--ent-lower-views`.
  }];
  let options = [
    Option<"guards", "guards", "bool", /*default=*/"true",
           "Drop reads' checks that cannot fail">,
    Option<"once", "once", "bool", /*default=*/"true",
           "Check a loop's reads and appends once, before it">
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect", "::mlir::memref::MemRefDialect",
    "::mlir::scf::SCFDialect"
  ];
}

def EntLowerViews : Pass<"ent-lower-views", "ModuleOp"> {
  let summary = "Read and write the world's columns by their addresses";
  let description = [{
    After `--ent-lower-to-loops` a column is a `memref.view` of the world's
    memory, and what is read and written of it a `memref.load` or
    `memref.store` through that view. A view is a memref of its own: a
    record of five values once it is lowered, made and taken apart for
    every column a function touches, which is most of what a program with
    many archetypes is lowered to.

    This pass gives each such load and store the address it needs instead
    (`llvm.getelementptr` from the memory's own address, `llvm.load`,
    `llvm.store`), and drops the views nothing else uses. It changes
    nothing in what the program does; run it last before the conversion
    to the LLVM dialect.

    Each such load and store of the world is told LLVM's type-based alias
    analysis (TBAA) which part of the world it is in: the views of the
    world, by their bytes, those that overlap taken together; a part of
    single values (a count, a unique's field) a type of its own, and all
    the rows one type. So LLVM knows that a store to a row does not change
    a count, and keeps a count in a register through a loop. (Rows of one
    buffer and another's are not told apart: that let LLVM make a loop of
    scattered writes into scatters, slower here than one at a time.)
    What is read or written otherwise is told nothing, and may be any of
    them. Only with `tbaa` (tools/ent: ENT_TBAA=1): measured on
    2026-11-06 it paid in one loop and cost in another, and nothing either
    way in entsat, the epidemic or beecs (bench/RESULTS.md).
  }];
  let options = [
    Option<"tbaa", "tbaa", "bool", /*default=*/"false",
           "Tell LLVM which part of the world each load and store is in">
  ];
  let dependentDialects = [
    "::mlir::LLVM::LLVMDialect", "::mlir::arith::ArithDialect",
    "::mlir::memref::MemRefDialect"
  ];
}

def EntPrintAccess : Pass<"ent-print-access", "ModuleOp"> {
  let summary = "Report the columns each system reads and writes";
  let description = [{
    Emits one remark per system listing the columns
    (`Archetype.Component.field`) it reads and writes, as derived from its
    `ent.get` and `ent.set` ops, and points at the op that makes a system
    opaque, if any. Meant for tests and for inspecting the analysis that
    `--ent-schedule` relies on.
  }];
}

def EntWorldMap : Pass<"ent-world-map", "ModuleOp"> {
  let summary = "Write the program's world map: its world, its systems, "
                "and its entities' lifecycle";
  let description = [{
    Writes, as lines of tab-separated fields (lib/Ent/Transforms/
    WorldMap.cpp says each record), the program's components, resources
    and archetypes; each system's reads and writes, queries and the
    changes it makes to entities (spawns, adds, removes, despawns, and
    what each does in each archetype); each schedule's runs with the stage
    ent-schedule would give them and why a run waits; and the entities'
    lifecycle along `main`: states (an archetype with the optional
    components of the lens present) and the flows between them, run by
    run. For `ent map`. Changes nothing.
  }];
  let options = [
    Option<"out", "out", "std::string", /*default=*/"\"\"",
           "The file to write the map to (standard output where none)">,
    Option<"lens", "lens", "std::string", /*default=*/"\"\"",
           "The components whose presence the entities' states tell, "
           "joined with commas (\"*\": all); where none, those the program "
           "declares itself (not in `library`) and adds or removes">,
    Option<"library", "library", "std::string", /*default=*/"\"\"",
           "Folders, joined with commas, of modules that are not the "
           "program's own (the compiler's lib and devices)">,
  ];
}

def EntMemoryMap : Pass<"ent-memory-map", "ModuleOp"> {
  let summary = "Write how the world's memory is laid out, for ent map";
  let description = [{
    Lays the world out as the lowering and the C header do (after
    `--ent-indexes`) and writes, as lines of tab-separated fields, its
    bytes as a tree: the world; its kinds of arrays (archetypes, uniques,
    relations, buffers, indexes, the queries' room for what they send,
    event logs, the entities' table); each archetype, unique, ...; its
    components or parts; their fields. Every byte placed is in one leaf
    (what aligning an array left before it, its own): from the stretches
    the layout placed, each cut where an array of the world starts.
    Appended to `out` (lib/Ent/Transforms/WorldMap.cpp says each record).
    Changes nothing.
  }];
  let options = [
    Option<"out", "out", "std::string", /*default=*/"\"\"",
           "The file to add the records to (standard output where none)">,
  ];
}

def EntFusionMap : Pass<"ent-fusion-map", "ModuleOp"> {
  let summary = "Write which runs of each schedule are fused, for ent map";
  let description = [{
    Plans the fusion of each schedule's runs as `ent-lower-to-loops`
    (`fuse-systems`) does, after `--ent-indexes` as `ent build` runs it,
    and writes it as lines of tab-separated fields: each run's group of
    fused runs (one loop per archetype for all of them), or why it is in
    none; why each group could not take the run after it; what else in a
    schedule ends a group; the archetypes each group's loops go over.
    Appended to `out` (lib/Ent/Transforms/WorldMap.cpp says each record).
    Changes nothing.
  }];
  let options = [
    Option<"out", "out", "std::string", /*default=*/"\"\"",
           "The file to add the records to (standard output where none)">,
  ];
}

def EntSchedule : Pass<"ent-schedule", "ModuleOp"> {
  let summary = "Group the runs of each schedule into parallel stages";
  let description = [{
    Two runs conflict if one writes a column the other reads or writes, or
    if either system has effects outside component access. Each run is
    placed in the earliest stage after every earlier run it conflicts with,
    so runs within a stage commute and program order between conflicting
    runs is kept.

    An op in the schedule body with memory effects acts as a barrier:
    runs before it are staged before it, runs after it after it. Ops
    without effects stay where they are. Schedules that already contain
    stages are left unchanged.
  }];
  let options = [
    Option<"explain", "explain", "bool", /*default=*/"false",
           "Emit a remark on each run that has to wait, naming the run it "
           "waits for and the conflict">,
  ];
}

def EntIndexes : Pass<"ent-indexes", "ModuleOp"> {
  let summary = "Keep each index up to date before what reads it";
  let description = [{
    An index (a buffer with an `ent.index` attribute, see `index` in
    docs/syntax.md) holds the entities that have its components in the
    order of a key, with fields copied from them. Its rows are made by a
    system the index declares (`update`), which also sets a unique
    (`fresh`); others (`stale`, `moved`) clear it.

    In every schedule, a run of `update` on the condition that the index
    is not fresh (and that of the run it goes before, if it has one)
    goes before each run of a system that reads the index
    (its rows, or the field each entity keeps its row in); a run of
    `moved` after each run of a system that changes which entities have
    its components (spawns, despawns, moves), and of `stale` after each
    one that writes only the key or the fields it copies. After `stale`
    the update writes each entity's values into its own row and puts the
    rows in order again; after `moved` it makes the index anew. An extern
    system that declares no access reads it and moves. So the index is made again, once, before the first
    read after a change, and between systems: what reads it sees it as it
    is when its system starts.

    With `gpu`, an index that has a form made on the GPU (`gpu_update`,
    a Morton index's) is made so where all that reads it are gpu systems
    and no system on the CPU writes its key or what it copies: then its
    rows are not copied over.

    With `ranks`, a partition is kept as a set for each value (each rank
    keeps them whole), made anew every time: not the archetype's rows by
    its values, which would move entities between ranks, nor mended by
    reactive `for`s, which a `for` over distributed entities is not yet.
  }];
  let options = [
    Option<"gpu", "gpu", "bool", /*default=*/"false",
           "Make an index on the GPU where only gpu systems read it and "
           "write what it is made of">,
    Option<"ranks", "ranks", "bool", /*default=*/"false",
           "Built for many ranks: a partition is kept as sets, made anew "
           "every time">,
    Option<"remarks", "remarks", "bool", /*default=*/"true",
           "Say in a remark of an index that nothing reads that it is not "
           "made">,
  ];
}

def EntInferIndexes : Pass<"ent-infer-indexes", "ModuleOp"> {
  let summary = "Find the indexes that would serve the program's `for`s";
  let description = [{
    Before `--ent-indexes`: of each `for` that visits every entity of its
    archetypes where an index the program does not declare would visit
    only some, a remark naming the declaration that would (`index Name of
    C by f partition`, `.. hash`). Only an index `--ent-indexes` would
    use for it (the same conditions), and one for each field. With
    `out`, the declarations are written to that file, one a line, which
    `ent-translate --import-ent --inferred=<file>` reads as if the
    program declared them (`ent build --infer-indexes`). With `times`
    (a trace's, `ent build --tune`), only `for`s whose loops took at
    least `worth` of the traced run; the remark says how long.
  }];
  let options = [
    Option<"out", "out", "std::string", /*default=*/"\"\"",
           "Write the declarations of the indexes found to this file">,
    Option<"remarks", "remarks", "bool", /*default=*/"true",
           "Say each, a remark at the `for` it would serve">,
    Option<"times", "times", "std::string", /*default=*/"\"\"",
           "How long each place's loops took in a trace (a JSON file, "
           "`ent build --tune`): only `for`s that took long enough">,
    Option<"worth", "worth", "double", /*default=*/"0.01",
           "With `times`, the share of the traced run a `for`'s loops "
           "take at least to be served">,
  ];
}

def EntOneThread : Pass<"ent-one-thread", "ModuleOp"> {
  let summary = "Say which `for`s do much on one thread that all could share";
  let description = [{
    A `for` that destroys, spawns or moves entities, or that acts (calls a
    proc, gives a unique a value), runs on one thread in a build with
    --parallel too, and with it all else that is in its body. Where that
    has a `for` of its own over other entities, or over the rows of a
    buffer, which only reads and may be long (as many turns as a loop
    runs on many threads from: `parallel-min-entities`), a remark says so:
    that search could go into a `for` of its own, which keeps what it
    finds in a field, and the second one acts on it. Of systems that run
    over and over only. With `times` (a trace's, `ent build --tune`), only
    `for`s whose loops took at least `worth` of the traced run and
    `worth-call` microseconds a call, with or without such a search in
    them; the remark says how long. It changes nothing.
  }];
  let options = [
    Option<"least", "parallel-min-entities", "int64_t",
           /*default=*/"1000000",
           "From how many turns on a search is long">,
    Option<"times", "times", "std::string", /*default=*/"\"\"",
           "How long each place's loops took in a trace (a JSON file, "
           "`ent build --tune`)">,
    Option<"worth", "worth", "double", /*default=*/"0.05",
           "With `times`, the share of the traced run a `for`'s loops "
           "take at least to be named">,
    Option<"worthCall", "worth-call", "double", /*default=*/"50",
           "With `times`, the microseconds one call of them takes at "
           "least">,
  ];
}

def EntTextJoins : Pass<"ent-text-joins", "ModuleOp"> {
  let summary = "Say which `+=` in a loop copies all the text it adds to";
  let description = [{
    A text made of n pieces in a loop takes time in proportion to its length
    where each piece is added to it where it is, and to n times its length
    where all of it is copied for each. A remark at the `+=` (or the join)
    says where it is copied: the text of a var that something else may still
    have (as the lowering decides it: TextAppends.h), whose copies also stay
    until the schedule is done; and a field's or a unique's, which keeps no
    room for more. Not of a loop that is known to be short, nor of a text
    that the loop begins anew at some turns; and not of a `for` over
    entities in turn that adds to a unique, for which there is no better
    way. It changes nothing.
  }];
  let options = [
    Option<"least", "least-turns", "int64_t", /*default=*/"100",
           "From how many turns on a loop whose turns are known is long">,
  ];
}

#endif // ENT_PASSES
