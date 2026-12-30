# Portable GPU compute and rendering in ent-lang

**Status — proposal, 29 December 2026.** The current GPU backend is CUDA.
The targets, options and rendering interfaces below are proposed work.
Check off a task when its tests and measurements are in the repository.

## Goal

Run the same simulation on NVIDIA, AMD, Intel and Apple GPUs. Let a renderer
read the resulting component columns without a round trip through the CPU.
Keep headless execution, existing raylib programs and CPU builds working.

The first demonstration is a million moving particles. Each has a position
and velocity. Color comes from speed. A headless run and a windowed run
must produce the same simulation state. At steady state the windowed run
must transfer **zero particle bytes to the host per frame**. A separate
validation run can read the final state back.

The motivation is measurable. In the [original experiment](gpu.md), a frame
for ten million entities took 3.75 ms with resident data, while reading the
world back took 29.5 ms. Those numbers describe that workload and hardware.
Measure the new example independently.

## Architecture to test

```text
ent-lang systems, schedule, access analysis and fusion
                         |
             GPU loops and outlined kernels
                /                     \
       NVVM -> PTX              portable kernel interface
            |                            |
           CUDA                       SPIR-V
            |                       /         \
         NVIDIA                Vulkan       SPIRV-Cross -> MSL
                             /   |   \               |
                        NVIDIA  AMD  Intel          Metal
                                                     |
                                                    Apple
```

Keep CUDA as a working backend and a reference for correctness and speed.
Try Vulkan on NVIDIA first so both backends can be measured on the same
machine. Use Vulkan for AMD and Intel, then test native Metal with translated
shaders on Apple Silicon. Reconsider the translation path if it cannot
preserve required semantics. A future WebGPU subset could share the kernel
interface. Browser support is outside the first release.

### Where to work

| Area | Starting point | Change |
| --- | --- | --- |
| Build and target selection | [tools/ent](../tools/ent), `gpu_passes` | Keep shared loop mapping and outlining, branch before NVVM conversion. Avoid probing for CUDA on other targets. |
| Kernel generation | [LowerToLoops.cpp](../lib/Ent/Transforms/LowerToLoops.cpp) | Audit pointer arithmetic, LLVM operations, memory spaces, barriers and NVVM intrinsics before choosing the exact split. |
| Kernel identity | [GpuKernelNames.cpp](../lib/Ent/Transforms/GpuKernelNames.cpp) | Preserve names across targets for diagnostics and profiling. |
| Runtime | [devices/gpu.c](../devices/gpu.c) | Separate residency and dirty ranges from allocation, transfers, module loading, dispatch, synchronization and timing. Audit embedded PTX helpers too. |
| Rendering | [window](../devices/window.c), [scene](../devices/scene.c), [mesh](../devices/mesh.c) | Keep raylib available. Prototype a presentation path that shares a device and allocations with compute. |
| Validation | [GPU integration tests](../test/Integration/gpu.test), [benchmarks](../bench/gpu/) | Run the same fixtures per backend and compare with CPU results. |

The portable kernel interface should describe buffer bindings, byte offsets,
field widths, alignment, scalar parameters, scratch storage, workgroup size
and required device features. Start with a world buffer and explicit offsets.
Check binding limits and overflow before dispatch. Test worlds larger than
a single binding before promising support for them. Preserve the existing
column layout wherever possible.

## Execution plan

### 0. Establish a baseline and prove the compiler path

- [ ] Record the compiler revision, GPU, driver and toolchain. Run the existing
  GPU suite on CUDA. Save CPU and CUDA outputs for a small fixture.
- [ ] Add a self-contained integer movement fixture with 32-bit fields, a
  fixed seed, bounded arithmetic and a row count that leaves a partial
  workgroup. Include zero rows and one row in the test matrix.
- [ ] Capture the outlined kernel before NVVM conversion. List operations
  that cannot lower directly to the [MLIR SPIR-V dialect](https://mlir.llvm.org/docs/Dialects/SPIR-V/).
  Verify which passes and libraries the project toolchain actually includes.
- [ ] Lower that one kernel, validate the module with `spirv-val` for the
  selected Vulkan environment and execute it through a minimal Vulkan harness.
  Compare every output field with CPU and CUDA.

**Exit check** — Commit a reproducible test and the lowering findings.
Decide whether to convert outlined kernels directly or introduce an earlier
portable representation. Do this before a large runtime refactor.

### 1. Separate runtime policy from device operations

- [ ] Extract the shared state machine for column ownership, dirty ranges,
  scheduling waits and transfer accounting. Keep the existing CUDA launch
  entry points as adapters.
- [ ] Define operations for allocation, release, upload, download, pipeline
  creation, dispatch, barriers, waits and profiling. Document ownership
  and lifetime for each handle.
- [ ] Add explicit target selection, provisionally `ent build --gpu=vulkan`,
  `--gpu=cuda` and later `--gpu=metal`. Preserve existing `--gpu` behavior.
  Report the selected device and backend in diagnostic output.

**Exit check** — Existing CPU and CUDA tests still pass. Compare kernel
counts, transfer bytes and timings against step 0. Explain regressions.

### 2. Run ordinary systems on Vulkan

- [ ] Replace the harness with compiler-generated host launches and embedded
  validated shader modules. Make Vulkan dependencies optional for CPU builds.
- [ ] Implement parameters, bounds checks, presence flags, column offsets,
  scratch space, synchronization and resource cleanup.
- [ ] Test fused systems, mixed CPU/GPU schedules and repeated frames.
  Verify that only data needed by a CPU reader comes back.
- [ ] Run on an NVIDIA device, then an AMD device and an Intel device.
  Record capabilities and unsupported tests separately for each.

**Exit check** — The million-particle headless example runs on all three
vendors for 1,000 steps. Compare final component bytes with the CPU.
No CPU fallback may count as a GPU pass.

### 3. Expand coverage and protect determinism

- [ ] Inventory requirements per kernel. Include 64-bit integers and floats,
  storage widths, atomics, subgroup operations and shared memory limits.
- [ ] Replace assumptions about 32-lane warps in portable code. Start with
  workgroup implementations of prefix sums, reductions, stable partition
  and radix sort. Keep specialized CUDA paths. Test duplicate keys and
  partial groups before using these primitives for spatial indexes.
- [ ] Port lookups, sends, ordered operations and index construction in
  separate changes. Use existing GPU tests for each feature.
- [ ] Check contraction, rounding, division, square root, signed zero, NaNs
  and subnormals against the existing CPU semantics. Query
  [Vulkan floating-point controls](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceFloatControlsProperties.html)
  and test actual generated code.
- [ ] For an unsupported operation, identify the system, operation and missing
  capability. Use a proven equivalent implementation or reject the target.
  Allow CPU fallback only under an explicit policy and report it.

**Exit check** — Publish a per-device test matrix showing passes, unsupported
features and failures. A numerical tolerance cannot replace a required
byte comparison. Repeat runs with different legal workgroup sizes.

### 4. Bring up Metal on Apple Silicon

- [ ] Translate the step 0 module with [SPIRV-Cross](https://github.com/KhronosGroup/SPIRV-Cross),
  compile the Metal shader and verify binding offsets and results.
- [ ] Implement Metal pipelines, buffers, command submission and waits.
  Test the capability diagnostics from step 3 early, especially for 64-bit
  operations and floating-point behavior.
- [ ] Compare shared allocations with private GPU buffers plus copies.
  Track access ownership even when CPU and GPU share physical memory.
  Test alternating CPU writes and GPU reads, and the reverse.

**Exit check** — Run the same headless example and applicable integration
tests on real Apple hardware. Record memory use, synchronization costs,
byte comparisons and gaps. Choose the memory policy from measurements.

### 5. Draw directly from resident columns

Start this experiment as soon as the Vulkan movement kernel works. It can
proceed independently of full index support and Metal bring-up.

- [ ] Use the same Vulkan device for compute and drawing. Start with a fixed
  instanced quad per particle. Read position and velocity as storage buffers
  in the vertex stage and derive color from speed. Avoid per-entity CPU calls.
- [ ] Declare presentation reads to the scheduler. Insert a compute-write
  to graphics-read dependency and protect buffers from reuse until drawing
  finishes. Test multiple frames in flight, resize and shutdown.
- [ ] For filtered entities, compare drawing through a GPU-generated list
  of visible rows with direct column reads. Keep counts on the GPU where
  possible. Record any temporary storage and GPU-side packing.
- [ ] Repeat on Metal. Keep CUDA/graphics interop as a separate decision.
  On NVIDIA the first demonstration uses Vulkan for both stages.

**Exit check** — Compare headless and windowed simulation bytes after the
same fixed inputs and step count. Verify the steady-state transfer budget
using runtime counters and a GPU capture. Report simulation, draw, present
and CPU wait times separately, with warm-up and vertical sync documented.

## Rendering language design

First implement one resident drawing operation behind a device interface.
Use that experiment to decide whether new syntax buys enough to justify
a language change. The following is illustrative and does not compile today.

```ent
render system draw() {
    for p: Position, v: Velocity {
        circle(p.x, p.y, 2.0, speed_color(v.x, v.y))
    }
}
```

Presentation can read simulation components and write presentation resources.
It cannot mutate the simulation. Define draw order for overlapping transparent
objects explicitly. Hardware rasterization, texture filtering and blending
may vary across devices. Keep those pixels outside the simulation's byte
guarantee. If pixels feed back into simulation, generate them through a
compute path that meets the simulation's determinism requirements.

Possible extensions, in order of evidence from real examples:

1. **Component drawing** — sprites, lines, point clouds, mesh instances,
   graph edges and heat maps.
2. **Programmable shading** — investigate checked ent-lang functions for
   vertex and fragment work before introducing a separate shader language.
3. **Compute rendering** — use ordinary systems for image processing,
   volume rendering, ray tracing or software rasterization.
4. **Browser execution** — assess a WebGPU-compatible subset against the
   same fixtures and rendering example.

## Planning estimates

Rough engineering effort for one experienced compiler and GPU engineer
with access to the hardware. These overlap and are not delivery dates.
Re-estimate after the first validated kernel and the first Metal experiment.

| Work | Engineer-weeks |
| --- | ---: |
| Runtime separation | 1–2 |
| First Vulkan kernels | 2–4 |
| Residency and general arguments | 2–4 |
| Parallel primitives and indexes | 4–8 |
| Metal and shared memory | 3–6 |
| Cross-vendor arithmetic and determinism | 4–8 |
| Resident 2D rendering | 2–4 |
| Optional instanced 3D rendering | 3–6 |

Full parity could take six to twelve months, especially if arithmetic needs
software implementations. Track the first working demo and full parity as
separate milestones.
