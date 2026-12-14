## The 15 unary operations of nim-compute (`cpu/backend.nim` `unaryValue` and
## `unaryGrad`) written once as generic Nim bodies, computed in the operand's
## type (CT-1), and the two kernels built from them.
## Not imported from nim-compute: the generator does not know nim-compute.

import std/math
import kernel_gen

type
  UnaryCode* = enum
    ## The same order as nim-compute's `UnaryOp`.
    ucNeg, ucAbs, ucSquare, ucSqrt, ucExp, ucLog, ucTanh,
    ucSigmoid, ucSilu, ucRelu, ucSoftplus, ucSignedSqrt,
    ucGeluTanh, ucScale, ucClamp

const
  geluC = 0.7978845608028654   ## sqrt(2 / pi)
  geluA = 0.044715

func log1pPos*[T: SomeFloat](e: T): T =
  ## log(1 + e) for e >= 0 without losing a small e: u - 1 is exact, and the
  ## ratio corrects log(u) for the rounding of 1 + e.
  let u = T(1) + e
  if u == T(1): e
  else: ln(u) * e / (u - T(1))

func unaryValue*[T: SomeFloat](op: UnaryCode, alpha, lo, hi, floor, x: T): T =
  case op
  of ucNeg: -x
  of ucAbs: abs(x)
  of ucSquare: x * x
  of ucScale: x * alpha
  of ucClamp: min(max(x, lo), hi)
  of ucRelu: max(x, T(0))
  of ucSqrt: sqrt(x)
  of ucExp: exp(x)
  of ucLog: ln(x)
  of ucTanh: tanh(x)
  of ucSigmoid: T(1) / (T(1) + exp(-x))
  of ucSilu: x / (T(1) + exp(-x))
  of ucSoftplus:
    # ggml's threshold: above 20 the two agree and exp would overflow later.
    if x > T(20): x else: log1pPos(exp(x))
  of ucSignedSqrt: copySign(sqrt(max(abs(x), floor)), x)
  of ucGeluTanh: T(0.5) * x * (T(1) + tanh(T(geluC) * (x + T(geluA) * x * x * x)))

func unaryGrad*[T: SomeFloat](op: UnaryCode, alpha, lo, hi, floor, x, y, g: T): T =
  case op
  of ucNeg: -g
  of ucScale: g * alpha
  of ucAbs: (if x > T(0): g elif x < T(0): -g else: T(0))
  of ucSquare: T(2) * x * g
  of ucClamp: (if x >= lo and x <= hi: g else: T(0))
  of ucRelu: (if x > T(0): g else: T(0))
  of ucSqrt: g / (T(2) * y)
  of ucExp: g * y
  of ucLog: g / x
  of ucTanh: g * (T(1) - y * y)
  of ucSigmoid: g * y * (T(1) - y)
  of ucSilu:
    let s = T(1) / (T(1) + exp(-x))
    g * s * (T(1) + x * (T(1) - s))
  of ucSoftplus: (if x > T(20): g else: g / (T(1) + exp(-x)))
  of ucSignedSqrt: (if abs(x) > floor: g / (T(2) * sqrt(abs(x))) else: T(0))
  of ucGeluTanh:
    let t = tanh(T(geluC) * (x + T(geluA) * x * x * x))
    g * (T(0.5) * (T(1) + t) + T(0.5) * x * (T(1) - t * t) * T(geluC) *
      (T(1) + T(3) * T(geluA) * x * x))

proc unaryForward*(op: UnaryCode, alpha, lo, hi, floor: float32,
                   x: openArray[float32], y: var openArray[float32],
                   i: ThreadIndex) {.deviceKernel.} =
  y[i] = unaryValue(op, alpha, lo, hi, floor, x[i])

proc unaryBackward*(op: UnaryCode, alpha, lo, hi, floor: float32,
                    x, y, g: openArray[float32], dx: var openArray[float32],
                    i: ThreadIndex) {.deviceKernel.} =
  dx[i] = unaryGrad(op, alpha, lo, hi, floor, x[i], y[i], g[i])

proc mulAdd*(a, b, c: openArray[float32], y: var openArray[float32],
             i: ThreadIndex) {.deviceKernel.} =
  y[i] = a[i] * b[i] + c[i]

# The same bodies without the generator, for KERNELGEN-01.
proc unaryForwardPlain*(op: UnaryCode, alpha, lo, hi, floor: float32,
                        x: openArray[float32], y: var openArray[float32],
                        i: ThreadIndex) =
  y[i] = unaryValue(op, alpha, lo, hi, floor, x[i])

proc unaryBackwardPlain*(op: UnaryCode, alpha, lo, hi, floor: float32,
                         x, y, g: openArray[float32], dx: var openArray[float32],
                         i: ThreadIndex) =
  dx[i] = unaryGrad(op, alpha, lo, hi, floor, x[i], y[i], g[i])

# Per-element functions for a hand-written (strided) kernel to call, for KERNELGEN-16.
func unaryValueF32*(op: UnaryCode, alpha, lo, hi, floor, x: float32): float32 =
  unaryValue(op, alpha, lo, hi, floor, x)

func unaryGradF32*(op: UnaryCode, alpha, lo, hi, floor, x, y, g: float32): float32 =
  unaryGrad(op, alpha, lo, hi, floor, x, y, g)

deviceFunctions(unaryLib, unaryValueF32, unaryGradF32)
