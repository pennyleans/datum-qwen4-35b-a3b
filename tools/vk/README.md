# Vulkan arithmetic check

Run `sh tools/vk/check.sh` at the repository root. The check needs no model.
Use C17 without fast math, Vulkan headers with `VK_KHR_shader_fma`, the
Vulkan loader, Python 3, glslangValidator and recent SPIRV-Tools with
`OpFmaKHR`. We tested Vulkan-Headers 1.4.351, glslang 15.1 and SPIRV-Tools
2026.4. The test uses one visible discrete or integrated GPU, Vulkan 1.2,
a compute queue, shaderInt64, shaderFmaFloat32, and binary32 RTE and
signed zero, infinity and NaN preservation.

The shader uses 32 logical lanes with barriers and the L-4 tree. The
compiler pass replaces explicit GLSL fused operations with OpFmaKHR,
checks NoContraction on separate operations and sets the float controls.
We validate the resulting SPIR-V before running it. For finite inputs,
the guarded shader recomputes operations at the subnormal boundary in
integers on the device. It does not request DenormPreserve.
If an input is infinite or NaN, the repair handles it before unpacking
finite significands. The exceptional test checks all 1,728 combinations
of twelve edge values. It compares NaN class, since the graph refuses
NaN results, and checks every other output bit for bit.

The test compares words against scalar C, including signed zeros, tie
cases, cancellation, the 32-stripe dot and the packed GT1 and GT2 products
from m1gt. The CPU generates and quantizes the test inputs. Only the two
projection digests describe GPU output. The check requires the expected
refusal with FMA masked and detects two independently changed shaders.

Set `NATIVE_PROBE=1` to also run the same cases without the subnormal
guards. This is a driver diagnostic. A match on finite samples cannot
establish a general denormal guarantee or full-model correctness.

## Forward pass with Vulkan matrix products

Run `sh tools/vk/forward.sh` for the tiny GT and MTP fixtures. For the
release weights, supply the absolute paths to the model and engram files
in that order. The script checks both file digests before running.
Set `VK_AUDIT=1` to recompute each projection with the CPU reference
and stop on the first differing word.

The probe uses a private build with `DF_VK_PROBE` to submit each coded
matrix as a unit. It stages weights and inputs through a fixed buffer,
dispatches one group per output row and waits for the results. The scalar
graph runs on the host, including activation quantization, attention,
nonlinear functions, state and token selection. No matrix type falls back
to a CPU product. The timing includes transfers and synchronization.
This tests correctness and does not measure a resident backend.

The test checks the chained logits digest at each batch size and compares
every output word to the step run. It checks both checkpoint rewind and
stash import. With an MTP block and a generated continuation, it also
compares decoding with three drafts to plain steps.

## Weight reuse

Set `VK_WEIGHT_MIB=14336` to allow up to 14 GiB of device allocations
for immutable weight slices. The default, zero, streams every matrix.
The accepted nonzero range is 8 to 16384 MiB. We allocate up to 128 MiB
at a time, share the pool across layers and evict least recently used
slices. A lookup uses the file mapping address and byte count, valid for
one loaded model. We stream F32 matrices because they can include mutable
state. A device allocation failure stops the test.

The printed counters accumulate across passes. Allocated bytes include
unused space. Peak used bytes count aligned slices. Uploaded and avoided
bytes count only cacheable weight data. Staged bytes also count streamed
weights, inputs and returned rows. These are logical byte counts. The pool
bound excludes the staging buffer and driver memory. A capped run on a
larger device cannot establish fit on a smaller one.

Run `cc -std=c17 tools/vk/cache_test.c -lvulkan -o /tmp/vk-cache-test`
and `/tmp/vk-cache-test` to check splitting, coalescing and repeated reuse
under pressure without a GPU. For device checks, run
`VK_WEIGHT_MIB=8 VK_AUDIT=1 sh tools/vk/forward.sh`.

## Pictures

Run `sh tools/vk/forward.sh --pictures` to exercise picture cells in the
tiny graph. Add the absolute path to the pinned BF16 projector to also
check the tower on `fixtures/vis.png`. A 1024 MiB weight pool is enough
to reuse the tower's BF16 matrices in this test.

The tower checks the final 30 rows against `vis_rows`. Vulkan runs its
matrix projections. The CPU runs image processing, attention, activation
functions and normalization. The separate picture script uses synthetic
rows, restores after each picture and checks 12 generated tokens with
zero, three and seven drafts. It covers both `tiny_pic_logits` and
`tiny_pic_gen`.

## HTTP checks

Run `VK_WEIGHT_MIB=32 VK_AUDIT=1 sh tools/vk/forward.sh --serve` for
the small chat model. The script starts the scalar and mixed servers
one at a time on loopback with one model each and exits after the checks.
It compares seven answer digests across OpenAI chat, text completions
and Ollama chat, including repeated prompts, a tool definition and a
supplied tool result.

Pass the release pair after `--serve` to request a tool call from GT1.
The test checks the function name and arguments, supplies a fixed reply
without invoking any tool and checks the follow-up and prefix reuse.
Adding the pinned BF16 projector selects a repeated image request with
`fixtures/vis.png` instead. These are functional tests of the mixed
graph, with a 512-token context. They do not compare GT1 service output
to a second implementation. Use the forward check for the logits pin.

## Short control

Run `sh tools/vk/forward.sh --control MODEL TABLE` with the stock
UD-IQ4_XS model and Q8_0 table. Use `VK_WEIGHT_MIB` to set the pool
and leave `VK_AUDIT` unset. The first pass checks all 7,946,240 logits
against `model_logits`. Three timed passes reset the context, keep the
weight pool warm, request the last prompt row and decode 27 steps. Each
pass checks all returned logit rows and greedy picks against the first.
The timers include greedy selection and exclude the digest checks.

For a short comparison, use the same files, `fixtures/model.txt` (five
tokens), a context of 512, greedy sampling and 28 outputs (one pick from
the prompt plus 27 decode steps) on the other runtime. Report the backend,
placement, cache settings and whether the weights were warm. A five-token
prompt does not measure sustained prefill on the 4,566-token fixture.
