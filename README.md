# nim-kernel-gen

One typed Nim proc becomes the CPU proc it already is, plus the Metal, CUDA and GLSL (Vulkan)
source of the same body as a device kernel.

```nim
import kernel_gen

proc axpy(a: float32, x: openArray[float32], y: var openArray[float32],
          i: ThreadIndex) {.deviceKernel.} =
  y[i] = a * x[i] + y[i]
```

adds axpyMetal, axpyCuda and axpyGlsl (source strings) and axpyParams (the kernel's argument list). What the
generator does not support is refused at compile time, with the place in the proc. The tests under
tests/external show the supported subset.

```sh
nim test       # the CPU, and the Metal kernels on macOS
nim testCuda   # on a machine with nvcc and an NVIDIA GPU
```

Apache-2.0.
