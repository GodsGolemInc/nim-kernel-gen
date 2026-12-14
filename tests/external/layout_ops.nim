## Kernels over strided layouts: `Layout.at` turns the thread's
## index into an element position, as the backends' `Desc`/`offsetOf` did.

import kernel_gen

type
  BinaryCode* = enum
    ## The same order as nim-compute's `BinaryOp`.
    bcAdd, bcSub, bcMul, bcDiv, bcMax, bcMin

func binaryF32*(op: BinaryCode, a, b: float32): float32 =
  ## max and min carry a NaN of either operand (unlike Nim's `max`).
  case op
  of bcAdd: a + b
  of bcSub: a - b
  of bcMul: a * b
  of bcDiv: a / b
  of bcMax: (if a != a or b != b: float32(NaN) elif b > a: b else: a)
  of bcMin: (if a != a or b != b: float32(NaN) elif b < a: b else: a)

proc positions*(o: var openArray[int32], l: Layout, i: ThreadIndex) {.deviceKernel.} =
  o[i] = int32(l.at(i))

proc binaryStrided*(a, b: openArray[float32], y: var openArray[float32],
                    la, lb, ly: Layout, op: BinaryCode, i: ThreadIndex) {.deviceKernel.} =
  y[ly.at(i)] = binaryF32(op, a[la.at(i)], b[lb.at(i)])

deviceKernels(layoutLib, positions, binaryStrided)
