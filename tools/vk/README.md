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

The test compares words against scalar C, including signed zeros, tie
cases, cancellation, the 32-stripe dot and the packed GT1 and GT2 products
from m1gt. The CPU generates and quantizes the test inputs. Only the two
projection digests describe GPU output. The check requires the expected
refusal with FMA masked and detects two independently changed shaders.

Set `NATIVE_PROBE=1` to also run the same cases without the subnormal
guards. This is a driver diagnostic. A match on finite samples cannot
establish a general denormal guarantee or full-model correctness.
