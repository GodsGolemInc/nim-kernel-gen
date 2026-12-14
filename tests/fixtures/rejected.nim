## Kernels the generator must reject at compile time (KERNELGEN-09, -10, -24).
## Each case is compiled on its own with `nim check -d:<case>` by
## tests/external/test_kernel_gen.nim.

import kernel_gen

when defined(caseIo):
  proc logged(x: float32): float32 =
    stdout.writeLine("x")
    x
  proc scaled(x: float32): float32 = logged(x) * 2
  proc k(x: openArray[float32], y: var openArray[float32], i: ThreadIndex) {.deviceKernel.} =
    y[i] = scaled(x[i])

when defined(caseRaise):
  import std/strutils
  proc parsed(x: float32): float32 = parseFloat("1.5").float32 + x
  proc k(x: openArray[float32], y: var openArray[float32], i: ThreadIndex) {.deviceKernel.} =
    y[i] = parsed(x[i])

when defined(caseSideEffect):
  var counter: int
  proc counted(x: float32): float32 =
    inc counter
    x
  proc k(x: openArray[float32], y: var openArray[float32], i: ThreadIndex) {.deviceKernel.} =
    y[i] = counted(x[i])

when defined(caseAlloc):
  proc k(x: openArray[float32], y: var openArray[float32], i: ThreadIndex) {.deviceKernel.} =
    let s = newSeq[float32](4)
    y[i] = x[i] + s[0]

when defined(caseLoop):
  proc k(x: openArray[float32], y: var openArray[float32], i: ThreadIndex) {.deviceKernel.} =
    var acc = 0'f32
    for j in 0 ..< 4: acc = acc + x[i]
    y[i] = acc

when defined(caseFloat64):
  proc k(x: openArray[float64], y: var openArray[float64], i: ThreadIndex) {.deviceKernel.} =
    y[i] = x[i]

when defined(caseNoIndex):
  proc k(x: openArray[float32], y: var openArray[float32], j: int) {.deviceKernel.} =
    y[j] = x[j]

when defined(caseReturn):
  proc k(x: openArray[float32], i: ThreadIndex): float32 {.deviceKernel.} =
    x[i]

when defined(caseObject):
  type Pair = object
    a, b: float32
  proc k(p: Pair, y: var openArray[float32], i: ThreadIndex) {.deviceKernel.} =
    y[i] = p.a

when defined(caseRecordOnly):
  proc k(x: openArray[float32], y: var openArray[float32], drops: var openArray[NanFlag],
         i: ThreadIndex) {.deviceKernel.} =
    y[i] = x[i]

when defined(caseWordOnly):
  proc k(x: openArray[float32], y: var openArray[float32], word: NanWord,
         i: ThreadIndex) {.deviceKernel.} =
    y[i] = x[i]

when defined(caseIntIndex):
  proc k(x: openArray[float32], y: var openArray[float32], j: int32, i: ThreadIndex) {.deviceKernel.} =
    y[i] = x[int(j)]

when defined(caseInt32Index):
  proc k(x: openArray[float32], y: var openArray[float32], j: int32, i: ThreadIndex) {.deviceKernel.} =
    y[i] = x[j]

when defined(caseElementConv):
  proc k(x: openArray[float32], y: var openArray[float32], i: ThreadIndex) {.deviceKernel.} =
    y[i] = x[Element(3)]

when defined(caseInProcNoModule):
  # KERNELGEN-24: a kernel inside a proc, and no deviceKernelModule() in this module.
  proc host() =
    proc inner(y: var openArray[float32], i: ThreadIndex) {.deviceKernel.} =
      y[i] = 1'f32
    var y = @[0'f32]
    for i in threadIndices(y.len): inner(y, i)
  host()
