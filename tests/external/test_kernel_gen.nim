## E tests of the phase 1 generator.
##
## The Metal checks run on macOS. The CUDA checks run under -d:kernelGenCuda
## (`nim testCuda`) on a machine with nvcc and an NVIDIA GPU; nvcc is
## $NVCC or /opt/cuda/bin/nvcc, the architecture $KERNELGEN_CUDA_ARCH or `native`.

import std/[unittest, math, os, osproc, random, streams, strutils, sequtils, tables]
import kernel_gen
import unary_ops
import nan_ops
import fma_funcs
import layout_ops
import export_ops

const
  root = currentSourcePath().parentDir.parentDir.parentDir
  genDir = root / "bin" / "gen"
  harnessDir = root / "tests" / "harness"
  tau = pow(2.0, -126.0)       # CT-8/CT-9 absolute floor
  u32 = pow(2.0, -24.0)        # unit roundoff of float32
  alpha = 0.75'f32
  lo = -1.5'f32
  hi = 2.0'f32
  floorV = 1e-3'f32

let
  nonTransForward = {ucNeg, ucAbs, ucSquare, ucScale, ucClamp, ucRelu, ucSqrt, ucSignedSqrt}
  transGrad = {ucSilu, ucSoftplus, ucGeluTanh}

# --- inputs -----------------------------------------------------------------

proc inputs(): seq[float32] =
  var r = initRand(20261111)
  for k in 0 ..< 4096: result.add float32(r.rand(-3.0 .. 3.0))
  for k in 0 ..< 4096: result.add float32(r.rand(-30.0 .. 30.0))
  result.add [NaN.float32, Inf.float32, NegInf.float32, 0'f32, -0'f32,
    1e-30'f32, -1e-30'f32, 20'f32, 20.000002'f32, 19.999998'f32, -20'f32,
    1e-7'f32, -1e-7'f32, 1.5'f32, -1.5'f32, 2'f32, 1e-3'f32, -1e-3'f32, 88'f32, -88'f32]

proc grads(n: int): seq[float32] =
  var r = initRand(7)
  for k in 0 ..< n: result.add float32(r.rand(-2.0 .. 2.0))

# --- bytes ------------------------------------------------------------------

proc f32Bytes(xs: openArray[float32]): string =
  let s = newStringStream()
  for x in xs: s.write(x)
  s.data

proc u32Bytes(v: uint32): string =
  let s = newStringStream()
  s.write(v)
  s.data

proc i32Bytes(v: int32): string =
  let s = newStringStream()
  s.write(v)
  s.data

proc readU32s(data: string): seq[uint32] =
  let s = newStringStream(data)
  while not s.atEnd: result.add s.readUint32()

proc readI32s(data: string): seq[int32] =
  let s = newStringStream(data)
  while not s.atEnd: result.add s.readInt32()

proc readF32s(data: string): seq[float32] =
  let s = newStringStream(data)
  while not s.atEnd: result.add s.readFloat32()

proc argsFor(params: seq[KernelParam], scalars: Table[string, string],
             buffers: Table[string, seq[float32]], n: int): seq[string] =
  ## The kernel's arguments in the order `params` gives (KERNELGEN-11).
  for p in params:
    case p.kind
    of pkCount: result.add u32Bytes(uint32(n))
    of pkScalar, pkNanWord: result.add scalars[p.name]
    of pkBuffer: result.add f32Bytes(buffers[p.name])
    of pkNanRecord, pkLayout: result.add scalars[p.name]

# --- devices ----------------------------------------------------------------

proc run(cmd: string): tuple[output: string, exitCode: int] =
  execCmdEx(cmd, options = {poStdErrToStdOut, poUsePath})

when defined(macosx):
  proc metalCompiles(src, name: string): tuple[output: string, exitCode: int] =
    createDir(genDir)
    let path = genDir / name & ".metal"
    writeFile(path, src)
    run("xcrun -sdk macosx metal -c " & quoteShell(path) & " -o " &
      quoteShell(genDir / name & ".air"))

  var metalRunner = ""
  proc metalRunnerPath(): string =
    if metalRunner == "":
      createDir(root / "bin" / "harness")
      let exe = root / "bin" / "harness" / "metal_run"
      let (o, c) = run("clang -fobjc-arc -O2 -framework Foundation -framework Metal -o " &
        quoteShell(exe) & " " & quoteShell(harnessDir / "metal_run.m"))
      doAssert c == 0, o
      metalRunner = exe
    metalRunner

  proc runMetal(src, kernel: string, params: seq[KernelParam], args: seq[string],
                n: int): seq[string] =
    ## The buffers after the run, in argument order (scalars come back unchanged).
    createDir(genDir)
    let path = genDir / kernel & ".metal"
    writeFile(path, src)
    var cmd = quoteShell(metalRunnerPath()) & " " & quoteShell(path) & " " & kernel & " " & $n
    for k, a in args:
      let f = genDir / kernel & "_" & $k & ".bin"
      writeFile(f, a)
      cmd.add " " & quoteShell(f)
    let (o, c) = run(cmd)
    doAssert c == 0, o
    for k in 0 ..< args.len: result.add readFile(genDir / kernel & "_" & $k & ".bin.out")

when defined(kernelGenCuda):
  let nvcc = getEnv("NVCC", "/opt/cuda/bin/nvcc")
  let arch = getEnv("KERNELGEN_CUDA_ARCH", "native")
  const ct7 = "--fmad=false --ftz=false --prec-div=true --prec-sqrt=true"

  proc cudaCompiles(src, name: string): tuple[output: string, exitCode: int] =
    createDir(genDir)
    let path = genDir / name & ".cu"
    writeFile(path, src)
    run(quoteShell(nvcc) & " -cubin -arch=" & arch & " " & ct7 & " -o " &
      quoteShell(genDir / name & ".cubin") & " " & quoteShell(path))

  var cudaRunner = ""
  proc cudaRunnerPath(): string =
    if cudaRunner == "":
      createDir(root / "bin" / "harness")
      let exe = root / "bin" / "harness" / "cuda_run"
      let (o, c) = run(quoteShell(nvcc) & " -O2 -o " & quoteShell(exe) & " " &
        quoteShell(harnessDir / "cuda_run.cpp") & " -lcuda")
      doAssert c == 0, o
      cudaRunner = exe
    cudaRunner

  proc runCuda(src, kernel: string, params: seq[KernelParam], args: seq[string],
               n: int): seq[string] =
    let (o, c) = cudaCompiles(src, kernel)
    doAssert c == 0, o
    var cmd = quoteShell(cudaRunnerPath()) & " " & quoteShell(genDir / kernel & ".cubin") &
      " " & kernel & " " & $n
    for k, a in args:
      let f = genDir / kernel & "_" & $k & ".bin"
      writeFile(f, a)
      cmd.add " " & (if params[k].kind in {pkBuffer, pkNanRecord}: "b:" else: "s:") & quoteShell(f)
    let (o2, c2) = run(cmd)
    doAssert c2 == 0, o2
    for k in 0 ..< args.len:
      result.add(if params[k].kind in {pkBuffer, pkNanRecord}:
        readFile(genDir / kernel & "_" & $k & ".bin.out") else: args[k])

# --- comparisons --------------------------------------------------------------

proc isNaN32(x: float32): bool = x != x

proc sameBits(a, b: float32): bool =
  ## Bit equality; any NaN equals any NaN.
  if a.isNaN32 or b.isNaN32: return a.isNaN32 and b.isNaN32
  a == b and signbit(a) == signbit(b)

proc ulp32(r: float64): float64 =
  let a = abs(r)
  if a < pow(2.0, -126.0): return pow(2.0, -149.0)
  let (_, e) = frexp(a)
  pow(2.0, float64(e - 24))

proc within(y: float32, r: float64, bound: float64): bool =
  if r != r: return y.isNaN32
  if r == Inf or r == NegInf: return float64(y) == r
  if y.isNaN32: return false
  abs(float64(y) - r) <= bound

proc forwardBound(op: UnaryCode, r, x: float64): float64 =
  ## CT-9.
  case op
  of ucExp, ucLog: 4 * ulp32(r) + tau
  of ucTanh: 5 * ulp32(r) + tau
  of ucSigmoid, ucSilu, ucSoftplus: 8 * ulp32(r) + tau
  of ucGeluTanh: 8 * ulp32(r) + 4 * u32 * abs(x) + tau
  else: tau

proc reference(op: UnaryCode, x: float32): float64 =
  ## The same body computed in float64 and rounded to float32 (CT-9's reference value).
  float64(float32(unaryValue(op, float64(alpha), float64(lo), float64(hi),
    float64(floorV), float64(x))))

proc gradReference(op: UnaryCode, x, y, g: float32): float64 =
  unaryGrad(op, float64(alpha), float64(lo), float64(hi), float64(floorV),
    float64(x), float64(y), float64(g))

proc cpuForward(op: UnaryCode, xs: openArray[float32]): seq[float32] =
  result = newSeq[float32](xs.len)
  for i in threadIndices(xs.len): unaryForward(op, alpha, lo, hi, floorV, xs, result, i)

proc cpuBackward(op: UnaryCode, xs, ys, gs: openArray[float32]): seq[float32] =
  result = newSeq[float32](xs.len)
  for i in threadIndices(xs.len): unaryBackward(op, alpha, lo, hi, floorV, xs, ys, gs, result, i)

proc scalarArgs(op: UnaryCode): Table[string, string] =
  {"op": i32Bytes(int32(ord(op))), "alpha": f32Bytes([alpha]), "lo": f32Bytes([lo]),
   "hi": f32Bytes([hi]), "floor": f32Bytes([floorV])}.toTable

type DeviceRun = proc (src, kernel: string, params: seq[KernelParam], args: seq[string],
                       n: int): seq[string]

proc deviceForward(dev: DeviceRun, src: string, op: UnaryCode, xs: seq[float32]): seq[float32] =
  let args = argsFor(unaryForwardParams, scalarArgs(op), {"x": xs, "y": newSeq[float32](xs.len)}.toTable, xs.len)
  let outs = dev(src, "unaryForward", unaryForwardParams, args, xs.len)
  let yAt = unaryForwardParams.filterIt(it.name == "y")[0].slot
  readF32s(outs[yAt])

proc deviceBackward(dev: DeviceRun, src: string, op: UnaryCode,
                    xs, ys, gs: seq[float32]): seq[float32] =
  let args = argsFor(unaryBackwardParams, scalarArgs(op),
    {"x": xs, "y": ys, "g": gs, "dx": newSeq[float32](xs.len)}.toTable, xs.len)
  let outs = dev(src, "unaryBackward", unaryBackwardParams, args, xs.len)
  let at = unaryBackwardParams.filterIt(it.name == "dx")[0].slot
  readF32s(outs[at])

proc flushed(got, want: float32): bool =
  ## CT-8: a device may flush subnormals to zero; the difference is then within tau.
  let small = pow(2.0, -126.0)
  (abs(float64(got)) < small or abs(float64(want)) < small) and
    abs(float64(got) - float64(want)) <= tau

proc countBitMismatch(what: string, got, want, xs: seq[float32], allowFlush = false): int =
  for k in 0 ..< got.len:
    if not (sameBits(got[k], want[k]) or (allowFlush and flushed(got[k], want[k]))):
      if result < 3: echo "    ", what, " x=", xs[k], " got ", got[k], " want ", want[k]
      inc result

proc countForwardOutside(what: string, op: UnaryCode, got, xs: seq[float32]): int =
  for k in 0 ..< got.len:
    let r = reference(op, xs[k])
    if not within(got[k], r, forwardBound(op, r, float64(xs[k]))):
      if result < 3: echo "    ", what, " ", op, " x=", xs[k], " got ", got[k], " ref ", r
      inc result

proc countGradOutside(what: string, op: UnaryCode, got, xs, ys, gs: seq[float32]): int =
  ## CT-9's last row: (relative 1e-5, absolute 1e-5).
  for k in 0 ..< got.len:
    let r = gradReference(op, xs[k], ys[k], gs[k])
    if not within(got[k], r, 1e-5 + 1e-5 * abs(r)):
      if result < 3: echo "    ", what, " ", op, " x=", xs[k], " got ", got[k], " ref ", r
      inc result

template checkDevice(dev: DeviceRun, name, forwardSrc, backwardSrc: string, allowFlush: bool) =
  ## KERNELGEN-03/04 (Metal) and -06/07 (CUDA): every op, forward and backward.
  ## A template so that `check` belongs to the calling test.
  let xs = inputs()
  let gs = grads(xs.len)
  for op in UnaryCode:
    let cpu = cpuForward(op, xs)
    let got = deviceForward(dev, forwardSrc, op, xs)
    checkpoint(name & " forward " & $op)
    if op in nonTransForward:
      check countBitMismatch(name & " forward " & $op, got, cpu, xs, allowFlush) == 0
    else:
      check countForwardOutside(name, op, got, xs) == 0
      check countForwardOutside("cpu", op, cpu, xs) == 0
    let cpuDx = cpuBackward(op, xs, cpu, gs)
    let gotDx = deviceBackward(dev, backwardSrc, op, xs, cpu, gs)
    checkpoint(name & " backward " & $op)
    if op in transGrad:
      check countGradOutside(name, op, gotDx, xs, cpu, gs) == 0
      check countGradOutside("cpu", op, cpuDx, xs, cpu, gs) == 0
    else:
      check countBitMismatch(name & " backward " & $op, gotDx, cpuDx, xs, allowFlush) == 0

proc fusedInputs(): (seq[float32], seq[float32], seq[float32]) =
  ## a = b = 1 + 2^-12, c = -(1 + 2^-11): a*b + c is 2^-24 fused and 0 unfused.
  let a = float32(1.0 + pow(2.0, -12.0))
  let c = -float32(1.0 + pow(2.0, -11.0))
  (@[a, a], @[a, a], @[c, c])

proc deviceMulAdd(dev: DeviceRun, src: string): seq[float32] =
  let (a, b, c) = fusedInputs()
  let args = argsFor(mulAddParams, initTable[string, string](),
    {"a": a, "b": b, "c": c, "y": newSeq[float32](2)}.toTable, 2)
  readF32s(dev(src, "mulAdd", mulAddParams, args, 2)[3])

const recordWords = 8

let nanInputs = @[1.5'f32, -2.25, NaN.float32, 0, -0'f32, Inf.float32, NegInf.float32, 3]

proc cpuRecorded(kernel: string, xs: seq[float32], word: int32): (seq[float32], seq[int32], seq[uint32]) =
  ## The CPU proc's output (float or int) and record, from a cleared record.
  var rec = newSeq[NanFlag](recordWords)
  var yf = newSeq[float32](xs.len)
  var yi = newSeq[int32](xs.len)
  for i in threadIndices(xs.len):
    case kernel
    of "reluRecorded": reluRecorded(xs, yf, rec, NanWord(word), i)
    of "doubled": doubled(xs, yf, rec, NanWord(word), i)
    else: truncated(xs, yi, rec, NanWord(word), i)
  (yf, yi, rec.mapIt(uint32(it)))

proc deviceRecorded(dev: DeviceRun, src, kernel: string, params: seq[KernelParam],
                    xs: seq[float32], word: int32): (string, seq[uint32]) =
  ## The output buffer's bytes and the record, from a cleared record.
  let scalars = {"word": i32Bytes(word),
    "drops": u32Bytes(0'u32).repeat(recordWords)}.toTable
  let args = argsFor(params, scalars, {"x": xs, "y": newSeq[float32](xs.len)}.toTable, xs.len)
  let outs = dev(src, kernel, params, args, xs.len)
  let yAt = params.filterIt(it.name == "y")[0].slot
  let recAt = params.filterIt(it.kind == pkNanRecord)[0].slot
  (outs[yAt], readU32s(outs[recAt]))

proc expectedRecord(word: int): seq[uint32] =
  result = newSeq[uint32](recordWords)
  if word >= 0: result[word] = 1

template checkRecordedOn(dev: DeviceRun, name: string,
                         reluSrc, doubledSrc, truncSrc: string) =
  ## KERNELGEN-13 on a device: the same outputs and records as the CPU proc.
  for word in [5'i32, -1'i32]:
    let (cy, _, crec) = cpuRecorded("reluRecorded", nanInputs, word)
    let (dy, drec) = deviceRecorded(dev, reluSrc, "reluRecorded", reluRecordedParams, nanInputs, word)
    checkpoint(name & " relu word " & $word)
    check countBitMismatch("relu", readF32s(dy), cy, nanInputs) == 0
    check drec == crec
    check drec == expectedRecord(word)
    let (cy2, _, _) = cpuRecorded("doubled", nanInputs, word)
    let (dy2, drec2) = deviceRecorded(dev, doubledSrc, "doubled", doubledParams, nanInputs, word)
    check countBitMismatch("doubled", readF32s(dy2), cy2, nanInputs) == 0
    check drec2 == expectedRecord(-1)
    let finite = nanInputs.filterIt(it == it and abs(it) < 1e9)
    let (ty, trec) = deviceRecorded(dev, truncSrc, "truncated", truncatedParams, nanInputs.filterIt(abs(it) < 1e9 or it != it), word)
    let (_, cyi, ctrec) = cpuRecorded("truncated", nanInputs.filterIt(abs(it) < 1e9 or it != it), word)
    check readI32s(ty) == cyi
    check trec == ctrec
    check trec == expectedRecord(word)
    let (_, nrec) = deviceRecorded(dev, reluSrc, "reluRecorded", reluRecordedParams, finite, word)
    check nrec == expectedRecord(-1)

# --- tests ------------------------------------------------------------------

suite "phase 1 generator":

  # SPEC: KERNELGEN-01
  test "Given the 15 unary ops as deviceKernel procs When run on the CPU Then the results equal the same bodies without the pragma":
    let xs = inputs()
    let gs = grads(xs.len)
    for op in UnaryCode:
      var plain = newSeq[float32](xs.len)
      for i in threadIndices(xs.len): unaryForwardPlain(op, alpha, lo, hi, floorV, xs, plain, i)
      let gen = cpuForward(op, xs)
      check countBitMismatch("forward " & $op, gen, plain, xs) == 0
      var plainDx = newSeq[float32](xs.len)
      for i in threadIndices(xs.len):
        unaryBackwardPlain(op, alpha, lo, hi, floorV, xs, gen, gs, plainDx, i)
      check countBitMismatch("backward " & $op, cpuBackward(op, xs, gen, gs), plainDx, xs) == 0

  # SPEC: KERNELGEN-11
  test "Given scalar, read, written and ThreadIndex params When reading <name>Params Then they follow the proc order without the index and end with kg_count":
    check unaryBackwardParams.mapIt(it.name) ==
      @["op", "alpha", "lo", "hi", "floor", "x", "y", "g", "dx", "kg_count"]
    check unaryBackwardParams.mapIt(it.slot) == toSeq(0 .. 9)
    check unaryBackwardParams.mapIt(it.kind) ==
      @[pkScalar, pkScalar, pkScalar, pkScalar, pkScalar, pkBuffer, pkBuffer, pkBuffer, pkBuffer, pkCount]
    check unaryBackwardParams.filterIt(it.writable).mapIt(it.name) == @["dx"]
    check unaryBackwardParams[0].elem == skInt32
    check unaryBackwardParams[0].nimType == "UnaryCode"
    check unaryBackwardParams[5].elem == skFloat32
    check unaryBackwardParams[9].elem == skUInt32

  # SPEC: KERNELGEN-08
  test "Given a*b + c with inputs where fusing changes the result When the CPU proc runs Then it returns the unfused value":
    let (a, b, c) = fusedInputs()
    var y = newSeq[float32](2)
    for i in threadIndices(2): mulAdd(a, b, c, y, i)
    check y == @[0'f32, 0'f32]

  # SPEC: KERNELGEN-02
  test "Given the generated Metal source When compiled with xcrun metal Then it compiles with the CT-7 pragmas and no fast functions":
    when defined(macosx):
      for (name, src) in [("unaryForward", unaryForwardMetal), ("unaryBackward", unaryBackwardMetal),
                          ("mulAdd", mulAddMetal)]:
        let (o, c) = metalCompiles(src, name)
        checkpoint(o)
        check c == 0
        check "#pragma METAL fp contract(off)" in src
        check "#pragma METAL fp math_mode(safe)" in src
        check "fast::" notin src
    else:
      skip()

  # SPEC: KERNELGEN-03, KERNELGEN-04, KERNELGEN-12
  test "Given the unary kernels on Metal When computed Then non-transcendental bodies match the CPU proc bit for bit and the others are within CT-9":
    when defined(macosx):
      checkDevice(runMetal, "metal", unaryForwardMetal, unaryBackwardMetal, allowFlush = true)
    else:
      skip()

  # SPEC: KERNELGEN-08
  test "Given a*b + c with inputs where fusing changes the result When computed on Metal Then it returns the unfused value":
    when defined(macosx):
      check deviceMulAdd(runMetal, mulAddMetal) == @[0'f32, 0'f32]
    else:
      skip()

  # SPEC: KERNELGEN-05
  test "Given the generated CUDA source When compiled with nvcc and the CT-7 flags Then it compiles and uses no intrinsics":
    when defined(kernelGenCuda):
      for (name, src) in [("unaryForward", unaryForwardCuda), ("unaryBackward", unaryBackwardCuda),
                          ("mulAdd", mulAddCuda)]:
        let (o, c) = cudaCompiles(src, name)
        checkpoint(o)
        check c == 0
        for intrinsic in ["__expf", "__logf", "__tanhf", "__fdividef", "__powf", "__fmaf"]:
          check intrinsic notin src
    else:
      skip()

  # SPEC: KERNELGEN-06, KERNELGEN-07, KERNELGEN-12
  test "Given the unary kernels on CUDA When computed Then non-transcendental bodies match the CPU proc bit for bit and the others are within CT-9":
    when defined(kernelGenCuda):
      checkDevice(runCuda, "cuda", unaryForwardCuda, unaryBackwardCuda, allowFlush = false)
    else:
      skip()

  # SPEC: KERNELGEN-08
  test "Given a*b + c with inputs where fusing changes the result When computed on CUDA Then it returns the unfused value":
    when defined(kernelGenCuda):
      check deviceMulAdd(runCuda, mulAddCuda) == @[0'f32, 0'f32]
    else:
      skip()

  # SPEC: KERNELGEN-09
  test "Given kernels calling I/O, raising, side-effecting or allocating procs When compiled Then compilation fails naming the call and its effect":
    let cases = [
      ("caseIo", @["`scaled`", "logged", "writeLine", "IOError", "WriteIOEffect"]),
      ("caseRaise", @["`parsed`", "parseFloat", "ValueError"]),
      ("caseSideEffect", @["`counted`", "side effects"]),
      ("caseAlloc", @["`newSeq`", "allocates host memory"])]
    for (name, wants) in cases:
      let (o, c) = run(quoteShell(getCurrentCompilerExe()) & " check --hints:off -d:" & name &
        " " & quoteShell(root / "tests" / "fixtures" / "rejected.nim"))
      checkpoint(name & ": " & o)
      check c != 0
      for w in wants: check w in o

  # SPEC: KERNELGEN-10
  test "Given kernels in forms outside phase 1 When compiled Then compilation fails naming the form":
    let cases = [
      ("caseLoop", "loops are out of scope"),
      ("caseFloat64", "float64 is out of scope"),
      ("caseNoIndex", "needs one `ThreadIndex` parameter"),
      ("caseReturn", "returns nothing"),
      ("caseObject", "the type `Pair` has no device scalar")]
    for (name, want) in cases:
      let (o, c) = run(quoteShell(getCurrentCompilerExe()) & " check --hints:off -d:" & name &
        " " & quoteShell(root / "tests" / "fixtures" / "rejected.nim"))
      checkpoint(name & ": " & o)
      check c != 0
      check want in o

suite "record of dropped NaN":

  # SPEC: KERNELGEN-13
  test "Given kernels with a NaN record and word When run on the CPU Then a dropped NaN sets the word to 1 and nothing else":
    let (y, _, rec) = cpuRecorded("reluRecorded", nanInputs, 5)
    check y[2] == 0'f32
    check rec == expectedRecord(5)
    check cpuRecorded("reluRecorded", nanInputs, -1)[2] == expectedRecord(-1)
    let finite = nanInputs.filterIt(it == it)
    check cpuRecorded("reluRecorded", finite, 5)[2] == expectedRecord(-1)
    let (d, _, drec) = cpuRecorded("doubled", nanInputs, 5)
    check d[2] != d[2]
    check drec == expectedRecord(-1)
    let small = nanInputs.filterIt(abs(it) < 1e9 or it != it)
    let (_, ti, trec) = cpuRecorded("truncated", small, 3)
    check ti == small.mapIt(if it != it: 0'i32 else: int32(it))
    check trec == expectedRecord(3)

  # SPEC: KERNELGEN-13
  test "Given kernels with a NaN record and word When computed on Metal Then outputs and records equal the CPU proc's":
    when defined(macosx):
      checkRecordedOn(runMetal, "metal", reluRecordedMetal, doubledMetal, truncatedMetal)
    else:
      skip()

  # SPEC: KERNELGEN-13
  test "Given kernels with a NaN record and word When computed on CUDA Then outputs and records equal the CPU proc's":
    when defined(kernelGenCuda):
      checkRecordedOn(runCuda, "cuda", reluRecordedCuda, doubledCuda, truncatedCuda)
    else:
      skip()

  # SPEC: KERNELGEN-14
  test "Given a NaN record kernel When reading <name>Params and the source Then the record and word are their own kinds and the store is a plain 1":
    check reluRecordedParams.mapIt(it.kind) == @[pkBuffer, pkBuffer, pkNanRecord, pkNanWord, pkCount]
    check reluRecordedParams[2].elem == skUInt32
    check reluRecordedParams[2].writable
    check reluRecordedParams[3].elem == skInt32
    for src in [reluRecordedMetal, reluRecordedCuda]:
      check "drops[word] = 1u;" in src
      check "atomic" notin src
      check "+=" notin src
      check "|=" notin src

  # SPEC: KERNELGEN-15
  test "Given a NaN record without a word or a word without a record When compiled Then compilation fails naming the missing parameter":
    for (name, want) in [("caseRecordOnly", "a `NanWord` parameter"), ("caseWordOnly", "a `var openArray[NanFlag]` parameter")]:
      let (o, c) = run(quoteShell(getCurrentCompilerExe()) & " check --hints:off -d:" & name &
        " " & quoteShell(root / "tests" / "fixtures" / "rejected.nim"))
      checkpoint(name & ": " & o)
      check c != 0
      check want in o

# Hand-written wrappers with the argument layout of unaryForward / unaryBackward,
# calling the generated per-element functions (KERNELGEN-16).
const
  metalWrappers = """
kernel void unaryForward(constant int& op [[buffer(0)]], constant float& alpha [[buffer(1)]],
    constant float& lo [[buffer(2)]], constant float& hi [[buffer(3)]],
    constant float& fl [[buffer(4)]], device const float* x [[buffer(5)]],
    device float* y [[buffer(6)]], constant uint& n [[buffer(7)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  y[i] = kg_unaryValueF32(op, alpha, lo, hi, fl, x[i]);
}
kernel void unaryBackward(constant int& op [[buffer(0)]], constant float& alpha [[buffer(1)]],
    constant float& lo [[buffer(2)]], constant float& hi [[buffer(3)]],
    constant float& fl [[buffer(4)]], device const float* x [[buffer(5)]],
    device const float* y [[buffer(6)]], device const float* g [[buffer(7)]],
    device float* dx [[buffer(8)]], constant uint& n [[buffer(9)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  dx[i] = kg_unaryGradF32(op, alpha, lo, hi, fl, x[i], y[i], g[i]);
}
"""
  cudaWrappers = """
extern "C" __global__ void unaryForward(int op, float alpha, float lo, float hi, float fl,
    const float* x, float* y, unsigned int n) {
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  y[i] = kg_unaryValueF32(op, alpha, lo, hi, fl, x[i]);
}
extern "C" __global__ void unaryBackward(int op, float alpha, float lo, float hi, float fl,
    const float* x, const float* y, const float* g, float* dx, unsigned int n) {
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dx[i] = kg_unaryGradF32(op, alpha, lo, hi, fl, x[i], y[i], g[i]);
}
"""

suite "per-element functions for hand-written kernels":

  # SPEC: KERNELGEN-16
  test "Given deviceFunctions of the unary bodies When a hand-written kernel calls them Then the source names them kg_<proc> and has no kernel or pragma":
    for src in [unaryLibMetal, unaryLibCuda]:
      check "kg_unaryValueF32(" in src
      check "kg_unaryGradF32(" in src
      check "kernel void" notin src
      check "__global__" notin src
      check "#pragma" notin src
      check "#include" notin src

  # SPEC: KERNELGEN-16
  test "Given deviceFunctions called from hand-written Metal kernels When computed Then results match the CPU bodies as KERNELGEN-03/04 require":
    when defined(macosx):
      let src = "#include <metal_stdlib>\n#pragma METAL fp contract(off)\n" & unaryLibMetal & metalWrappers
      checkDevice(runMetal, "metal functions", src, src, allowFlush = true)
    else:
      skip()

  # SPEC: KERNELGEN-16
  test "Given deviceFunctions called from hand-written CUDA kernels When computed Then results match the CPU bodies as KERNELGEN-06/07 require":
    when defined(kernelGenCuda):
      let src = unaryLibCuda & cudaWrappers
      checkDevice(runCuda, "cuda functions", src, src, allowFlush = false)
    else:
      skip()

  # SPEC: KERNELGEN-17
  test "Given a module whose only generator call is deviceFunctions When its a*b + c proc runs on the CPU Then it returns the unfused value":
    let (a, b, c) = fusedInputs()
    check mulAddF(a[0], b[0], c[0]) == 0'f32

# --- strided layouts ---------------------------------

proc layoutOf(offset: int32, dims, strides: openArray[int32]): Layout =
  result = Layout(rank: int32(dims.len), offset: offset)
  for k in 0 ..< dims.len:
    result.dims[k] = dims[k]
    result.strides[k] = strides[k]

proc layoutBytes(l: Layout): string =
  let s = newStringStream()
  s.write(l.rank)
  s.write(l.offset)
  for v in l.dims: s.write(v)
  for v in l.strides: s.write(v)
  s.data

proc numel(l: Layout): int =
  result = 1
  for k in 0 ..< int(l.rank): result *= int(l.dims[k])

proc unravelled(l: Layout): seq[int32] =
  ## Each thread's position, unravelled row-major here, apart from `at`.
  for t in 0 ..< numel(l):
    var idx = newSeq[int](int(l.rank))
    var r = t
    for k in countdown(int(l.rank) - 1, 0):
      idx[k] = r mod int(l.dims[k])
      r = r div int(l.dims[k])
    var pos = int(l.offset)
    for k in 0 ..< int(l.rank): pos += idx[k] * int(l.strides[k])
    result.add int32(pos)

let testLayouts = @[
  layoutOf(3, [], []),                                    # rank 0
  layoutOf(0, [5'i32], [1'i32]),                          # contiguous
  layoutOf(0, [3'i32, 4], [1'i32, 3]),                    # transposed
  layoutOf(2, [3'i32, 4], [0'i32, 1]),                    # broadcast, offset
  layoutOf(3, [4'i32], [-1'i32]),                         # negative stride
  layoutOf(1, [2'i32, 3, 2], [6'i32, 1, 3]),              # rank 3
  layoutOf(5, [2'i32, 1, 3, 1, 2, 2], [12'i32, 0, 4, 7, 2, 1])]  # rank 6

proc cpuPositions(l: Layout): seq[int32] =
  result = newSeq[int32](numel(l))
  for i in threadIndices(numel(l)): positions(result, l, i)

proc devicePositions(dev: DeviceRun, src: string, l: Layout): seq[int32] =
  let n = numel(l)
  let args = argsFor(positionsParams, {"l": layoutBytes(l)}.toTable,
    {"o": newSeq[float32](n)}.toTable, n)
  readI32s(dev(src, "positions", positionsParams, args, n)[0])

# Binary inputs: a 3 x 4 output, `a` contiguous or transposed, `b` broadcast along rows.
let
  binA = @[1.5'f32, -2.25, NaN.float32, 0, -0'f32, Inf.float32, NegInf.float32, 1e-40'f32,
           3, -1e-40'f32, 7.5, -0.125]
  binB = @[NaN.float32, -0'f32, 2, Inf.float32]
  binLy = layoutOf(0, [3'i32, 4], [4'i32, 1])
  binLb = layoutOf(0, [3'i32, 4], [0'i32, 1])
  binLas = @[layoutOf(0, [3'i32, 4], [4'i32, 1]), layoutOf(0, [3'i32, 4], [1'i32, 3])]

proc flushedInput(v: float32): float32 =
  ## CT-8: a device may read a subnormal as a zero of the same sign.
  if v != 0 and abs(float64(v)) < pow(2.0, -126.0): copySign(0'f32, v) else: v

proc cpuBinary(op: BinaryCode, la: Layout, flush = false): seq[float32] =
  let (a, b) = if flush: (binA.mapIt(flushedInput(it)), binB.mapIt(flushedInput(it)))
               else: (binA, binB)
  result = newSeq[float32](12)
  for i in threadIndices(12): binaryStrided(a, b, result, la, binLb, binLy, op, i)

proc countBinaryMismatch(what: string, got: seq[float32], op: BinaryCode, la: Layout,
                         allowFlush: bool): int =
  ## Bit equality with the CPU proc; where the device may flush (Metal), the CPU proc on
  ## inputs with subnormals read as zeros is an equally valid answer (CT-8): a subnormal
  ## times infinity is then NaN, not infinity.
  let want = cpuBinary(op, la)
  let wantFlushed = cpuBinary(op, la, flush = true)
  for k in 0 ..< got.len:
    let ok = sameBits(got[k], want[k]) or
      (allowFlush and (sameBits(got[k], wantFlushed[k]) or flushed(got[k], want[k])))
    if not ok:
      if result < 3: echo "    ", what, " element ", k, " got ", got[k], " want ", want[k]
      inc result

proc deviceBinary(dev: DeviceRun, src: string, op: BinaryCode, la: Layout): seq[float32] =
  let scalars = {"la": layoutBytes(la), "lb": layoutBytes(binLb), "ly": layoutBytes(binLy),
                 "op": i32Bytes(int32(ord(op)))}.toTable
  let args = argsFor(binaryStridedParams, scalars,
    {"a": binA, "b": binB, "y": newSeq[float32](12)}.toTable, 12)
  readF32s(dev(src, "binaryStrided", binaryStridedParams, args, 12)[2])

template checkLayoutsOn(dev: DeviceRun, name, posSrc, binSrc: string, allowFlush: bool) =
  for l in testLayouts:
    checkpoint(name & " layout rank " & $l.rank)
    check devicePositions(dev, posSrc, l) == unravelled(l)
  for la in binLas:
    for op in BinaryCode:
      checkpoint(name & " binary " & $op)
      check countBinaryMismatch(name & " " & $op, deviceBinary(dev, binSrc, op, la),
        op, la, allowFlush) == 0

suite "strided layouts":

  # SPEC: KERNELGEN-18
  test "Given layouts of rank 0 to 6 When at runs in the CPU proc Then it gives the row-major unravelled positions":
    for l in testLayouts:
      check cpuPositions(l) == unravelled(l)

  # SPEC: KERNELGEN-18, KERNELGEN-19
  test "Given layouts and the strided binary kernel When computed on Metal Then positions and results equal the CPU proc's":
    when defined(macosx):
      checkLayoutsOn(runMetal, "metal", positionsMetal, binaryStridedMetal, allowFlush = true)
      let lib = "#include <metal_stdlib>\n#pragma METAL fp contract(off)\n" & layoutLibMetal
      checkLayoutsOn(runMetal, "metal lib", lib, lib, allowFlush = true)
    else:
      skip()

  # SPEC: KERNELGEN-18, KERNELGEN-19
  test "Given layouts and the strided binary kernel When computed on CUDA Then positions and results equal the CPU proc's":
    when defined(kernelGenCuda):
      checkLayoutsOn(runCuda, "cuda", positionsCuda, binaryStridedCuda, allowFlush = false)
      checkLayoutsOn(runCuda, "cuda lib", layoutLibCuda, layoutLibCuda, allowFlush = false)
    else:
      skip()

  # SPEC: KERNELGEN-19
  test "Given max and min with a NaN operand When the CPU proc runs Then the result is NaN":
    for la in binLas:
      for op in [bcMax, bcMin]:
        let y = cpuBinary(op, la)
        for t in 0 ..< 12:
          let (ai, bi) = (int(unravelled(la)[t]), int(unravelled(binLb)[t]))
          if binA[ai] != binA[ai] or binB[bi] != binB[bi]:
            check y[t] != y[t]

  # SPEC: KERNELGEN-20
  test "Given kernels with Layout params When reading <name>Params and the sources Then Layout is pkLayout, 56 bytes, and kg_Layout and kg_at are defined once":
    check sizeof(Layout) == 56
    check binaryStridedParams.mapIt(it.kind) ==
      @[pkBuffer, pkBuffer, pkBuffer, pkLayout, pkLayout, pkLayout, pkScalar, pkCount]
    for src in [positionsMetal, binaryStridedMetal, layoutLibMetal,
                positionsCuda, binaryStridedCuda, layoutLibCuda]:
      check src.count("struct kg_Layout {") == 1
      check src.count("int kg_at(") == 1
      check "int rank; int offset; int dims[6]; int strides[6];" in src
    for src in [layoutLibMetal, layoutLibCuda]:
      check "positions(" in src
      check "binaryStrided(" in src
      check "#include" notin src
      check "#pragma" notin src

  # SPEC: KERNELGEN-21
  test "Given kernels indexing with int or int32, or making an Element by conversion When compiled Then compilation fails asking for ThreadIndex or Layout.at":
    for name in ["caseIntIndex", "caseInt32Index", "caseElementConv"]:
      let (o, c) = run(quoteShell(getCurrentCompilerExe()) & " check --hints:off -d:" & name &
        " " & quoteShell(root / "tests" / "fixtures" / "rejected.nim"))
      checkpoint(name & ": " & o)
      check c != 0
      check "index with a `ThreadIndex` or `Layout.at`" in o

deviceKernelModule()

suite "consts follow the export mark":

  # SPEC: KERNELGEN-22
  test "Given a kernel without the export mark inside a proc When compiled and run on the CPU Then it gives the in-place values and its sources and params":
    proc local(): (seq[float32], string, string, seq[string]) =
      proc axpyLocal(a: float32, x: openArray[float32], y: var openArray[float32],
                     i: ThreadIndex) {.deviceKernel.} =
        y[i] = a * x[i] + y[i]
      let x = @[1'f32, 2, 3, 4]
      var y = @[10'f32, 20, 30, 40]
      for i in threadIndices(y.len): axpyLocal(2'f32, x, y, i)
      (y, axpyLocalMetal, axpyLocalCuda, axpyLocalParams.mapIt(it.name))
    let (y, metal, cuda, names) = local()
    var inPlace = @[10'f32, 20, 30, 40]
    let x = @[1'f32, 2, 3, 4]
    for k in 0 ..< inPlace.len: inPlace[k] = 2'f32 * x[k] + inPlace[k]
    check y == inPlace
    check "kernel void axpyLocal" in metal
    check "__global__ void axpyLocal" in cuda
    check names == @["a", "x", "y", "kg_count"]

  # SPEC: KERNELGEN-23
  test "Given kernels with and without the export mark When their params are read from another module Then only the marked one is visible":
    check filledPublicParams.mapIt(it.name) == @["y", "v", "kg_count"]
    check not compiles(filledPrivateParams)

  # SPEC: KERNELGEN-24
  test "Given a kernel inside a proc in a module without deviceKernelModule() When compiled Then it fails asking for deviceKernelModule()":
    let (o, c) = run(quoteShell(getCurrentCompilerExe()) & " check --hints:off -d:caseInProcNoModule " &
      quoteShell(root / "tests" / "fixtures" / "rejected.nim"))
    checkpoint(o)
    check c != 0
    check "call deviceKernelModule() at module level" in o
    check "only allowed at top level" notin o
    check "AssertionDefect" notin o


# --- GLSL ---------------------------------------------------

proc findGlslc(): string =
  ## $GLSLC, glslc on PATH, or the Android NDK's (shaderc); "" when none.
  if existsEnv("GLSLC"): return getEnv("GLSLC")
  let onPath = findExe("glslc")
  if onPath.len > 0: return onPath
  for ndk in [getEnv("ANDROID_NDK_HOME"), "/opt/homebrew/share/android-ndk"]:
    for host in ["darwin-x86_64", "linux-x86_64"]:
      let p = ndk / "shader-tools" / host / "glslc"
      if ndk.len > 0 and fileExists(p): return p
  ""

proc glslCompiles(glslc, src, name, defines: string): tuple[output: string, exitCode: int] =
  createDir(genDir)
  let path = genDir / name & ".comp"
  writeFile(path, src)
  run(quoteShell(glslc) & " --target-env=vulkan1.2 -fshader-stage=compute " & defines &
    " -o " & quoteShell(genDir / name & ".spv") & " " & quoteShell(path))

proc kernelPart(src: string): string =
  ## A standalone GLSL kernel without its header and prelude.
  let at = src.find(glslPrelude)
  doAssert at >= 0
  src.substr(at + glslPrelude.len)

suite "GLSL target":

  # SPEC: KERNELGEN-25
  test "Given every test kernel's GLSL, the deviceKernels fragment and the deviceFunctions When compiled with glslc for Vulkan 1.2 Then each compiles":
    let glslc = findGlslc()
    if glslc.len == 0:
      skip()
    else:
      for (name, src) in [("unaryForward", unaryForwardGlsl), ("unaryBackward", unaryBackwardGlsl),
                          ("mulAdd", mulAddGlsl), ("reluRecorded", reluRecordedGlsl),
                          ("doubled", doubledGlsl), ("truncated", truncatedGlsl),
                          ("positions", positionsGlsl), ("binaryStrided", binaryStridedGlsl),
                          ("filledPublic", filledPublicGlsl)]:
        let (o, c) = glslCompiles(glslc, src, name, "")
        checkpoint(name & ": " & o)
        check c == 0
      for kernel in ["positions", "binaryStrided"]:
        let (o, c) = glslCompiles(glslc, glslHeader & glslPrelude & layoutLibGlsl,
          "layoutLib_" & kernel, "-DK_" & kernel)
        checkpoint(kernel & ": " & o)
        check c == 0
      for (name, src) in [("unaryLib", unaryLibGlsl), ("fmaLib", fmaLibGlsl)]:
        let (o, c) = glslCompiles(glslc, glslHeader & glslPrelude & src & "\nvoid main() {}\n",
          name, "")
        checkpoint(name & ": " & o)
        check c == 0

  # SPEC: KERNELGEN-26
  test "Given the GLSL of kernels that divide, take square roots and exponentials When read Then they call the prelude's kg_div, kg_sqrt and kg_exp and never the built-ins":
    let body = kernelPart(unaryForwardGlsl) & kernelPart(unaryBackwardGlsl)
    for name in ["kg_div(", "kg_sqrt(", "kg_exp(", "kg_log(", "kg_tanh("]:
      check name in body
    for builtin in [" / ", " sqrt(", "(sqrt(", " exp(", "(exp(", " log(", "(log(", "inversesqrt"]:
      checkpoint(builtin)
      check builtin notin body.replace("kg_", "kg")

  # SPEC: KERNELGEN-27
  test "Given a kernel parameter named like a GLSL built-in (floor) When generated Then only the GLSL source renames it":
    check "float v_floor = kg_A.v_floor;" in unaryForwardGlsl
    check "constant float& floor [[buffer(" in unaryForwardMetal
    check unaryForwardParams.mapIt(it.name).contains("floor")

  # SPEC: KERNELGEN-28
  test "Given a helper that compares floats (max) When generated Then GLSL compares them through kg_le and kg_eq and Metal with the operators":
    check "result = ((kg_le(y, x) || (!kg_eq(y, y))) ? x : y);" in unaryForwardGlsl
    check "result = (((y <= x) || (!(y == y))) ? x : y);" in unaryForwardMetal
    for op in [" <= ", " < ", " == "]:
      checkpoint(op)
      check op notin kernelPart(unaryForwardGlsl).replace("kg_", "kg")
