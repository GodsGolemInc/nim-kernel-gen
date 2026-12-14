## Kernels that keep a record of dropped NaN (nim-compute's,
## ND-1): the host passes the record (`var openArray[NanFlag]`) and the word
## to set (`NanWord`); the generator does the rest.

import kernel_gen

proc reluRecorded*(x: openArray[float32], y: var openArray[float32],
                   drops: var openArray[NanFlag], word: NanWord,
                   i: ThreadIndex) {.deviceKernel.} =
  ## max compares a NaN away: relu(NaN) = 0 is a drop.
  y[i] = max(x[i], 0'f32)

proc doubled*(x: openArray[float32], y: var openArray[float32],
              drops: var openArray[NanFlag], word: NanWord,
              i: ThreadIndex) {.deviceKernel.} =
  ## Arithmetic carries a NaN through: never a drop.
  y[i] = x[i] * 2'f32

proc truncated*(x: openArray[float32], y: var openArray[int32],
                drops: var openArray[NanFlag], word: NanWord,
                i: ThreadIndex) {.deviceKernel.} =
  ## A cast to a dtype without NaN (NaN becomes 0): a drop.
  let v = x[i]
  y[i] = (if v != v: 0'i32 else: int32(v))
