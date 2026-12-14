## Kernels with and without the export mark (KERNELGEN-23): the test module
## reads their consts from outside.

import kernel_gen

proc filledPublic*(y: var openArray[float32], v: float32, i: ThreadIndex) {.deviceKernel.} =
  y[i] = v

proc filledPrivate(y: var openArray[float32], v: float32, i: ThreadIndex) {.deviceKernel.} =
  y[i] = v

# Read in this module, so the private kernel and its consts are used.
doAssert filledPrivateParams.len == 3
