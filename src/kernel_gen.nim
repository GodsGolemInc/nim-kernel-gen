## nim-kernel-gen: one typed Nim proc becomes the CPU proc it already is,
## plus the Metal, CUDA and GLSL (Vulkan) source of the same body as a device kernel.
##
## ```nim
## proc axpy(a: float32, x: openArray[float32], y: var openArray[float32],
##           i: ThreadIndex) {.deviceKernel.} =
##   y[i] = a * x[i] + y[i]
## ```
##
## adds `axpyMetal`, `axpyCuda`, `axpyGlsl` (source strings) and `axpyParams` (the
## kernel's argument list). The supported subset, the function table and the
## compile settings are in README.md.

import std/[macros, macrocache, effecttraits, math, strutils, tables, sets]

type
  ThreadIndex* = distinct int
    ## The element one device thread computes. A kernel proc takes exactly
    ## one; on the CPU, loop over `threadIndices`.

  ScalarKind* = enum
    skBool, skInt32, skUInt32, skFloat32

  ParamKind* = enum
    pkScalar   ## passed by value (Metal: `constant T&`)
    pkBuffer   ## an `openArray` (Metal: `device T*`)
    pkCount    ## the element count the generator appends; threads at or past it return
    pkNanRecord ## the record of dropped NaN, `var openArray[NanFlag]` (Metal: `device uint*`)
    pkNanWord  ## which word of the record this launch sets, `NanWord` (Metal: `constant int&`)
    pkLayout   ## a strided view's layout, `Layout` (Metal: `constant kg_Layout&`; CUDA: by value)

  KernelParam* = object
    name*: string        ## the Nim name (`kg_count` for pkCount)
    kind*: ParamKind
    elem*: ScalarKind    ## the scalar or the buffer's element type
    nimType*: string     ## the Nim type as written (an enum's name, for example)
    writable*: bool      ## a `var openArray`
    slot*: int           ## Metal `[[buffer(slot)]]` and the CUDA parameter position

  NanFlag* = distinct uint32
    ## One word of a record of dropped NaN: 0, or 1
    ## once a kernel dropped a NaN. A kernel that takes a `var openArray[NanFlag]` and a
    ## `NanWord` records ND-1 drops: after each store, when an input element it read was
    ## NaN and the stored value is not NaN (or has a type without NaN), it writes 1 to
    ## `record[word]`. It only ever writes the constant 1, never reads and changes the
    ## word, so the record does not depend on the order of the threads.

  NanWord* = distinct int32
    ## The word of the record a launch sets; negative records nothing. The caller
    ## chooses it (the generator knows no list of drop kinds).

const maxRank* = 6
  ## The most dims a `Layout` holds.

type
  Layout* {.bycopy.} = object
    ## A strided view as a kernel reads it: the element offset, then the dims and strides in
    ## elements, row-major. The bytes are those of the device type `kg_Layout` (14 int32).
    rank*, offset*: int32
    dims*, strides*: array[maxRank, int32]

  Element* = distinct int32
    ## A position in a buffer, made only by `at`: indexing with any other integer is refused,
    ## so an operation's number or a count is never taken for a position by mistake.

proc `==`*(a, b: NanFlag): bool {.borrow.}
proc `==`*(a, b: Element): bool {.borrow.}

func at*(l: Layout, i: ThreadIndex): Element {.raises: [].} =
  ## The position of thread `i`'s element: `i` unravelled row-major over `l.dims`, then
  ## `l.offset + sum(index * stride)`. The devices compute the same in `kg_at`.
  var off = l.offset
  var r = uint32(int(i))
  for k in countdown(int(l.rank) - 1, 0):
    let dim = uint32(l.dims[k])
    off += int32(r mod dim) * l.strides[k]
    r = r div dim
  Element(off)

template `[]`*[T](a: openArray[T], e: Element): T = a[int(e)]
template `[]=`*[T](a: var openArray[T], e: Element, v: T) = a[int(e)] = v

proc readNoting*(v: float32, seen: var bool): float32 {.inline, raises: [].} =
  ## An input element read by a kernel with a NaN record (inserted by `deviceKernel`).
  seen = seen or v != v
  v

proc noteDrop*(record: var openArray[NanFlag], word: NanWord, seen: bool,
               stored: float32) {.inline, raises: [].} =
  ## After a float store (inserted by `deviceKernel`): ND-1, a NaN read and not stored.
  if seen and stored == stored and int32(word) >= 0: record[int32(word)] = NanFlag(1)

proc noteDrop*[T: int32 | uint32 | bool](record: var openArray[NanFlag], word: NanWord,
                                       seen: bool, stored: T) {.inline, raises: [].} =
  ## After a store of a type without NaN: a NaN read is dropped.
  if seen and int32(word) >= 0: record[int32(word)] = NanFlag(1)

template `[]`*[T](a: openArray[T], i: ThreadIndex): T = a[int(i)]
template `[]=`*[T](a: var openArray[T], i: ThreadIndex, v: T) = a[int(i)] = v

iterator threadIndices*(n: Natural): ThreadIndex {.raises: [].} =
  ## The indices a launch of `n` threads covers, for running a kernel proc on the CPU.
  for k in 0 ..< n: yield ThreadIndex(k)

# --- generator (compile time) ---------------------------------------------

type
  Target = enum tMetal, tCuda, tGlsl

  Gen = object
    tgt: Target
    defs: string                    # helper definitions, callees first
    names: Table[string, string]    # helper instance (routineKey) -> C name
    used: HashSet[string]           # C names taken by helpers
    visiting: HashSet[string]       # helpers being emitted (recursion check)
    path: seq[string]               # kernel -> helper -> ... for messages
    inKernel: bool
    needRead: bool                  # emit kg_read (a kernel with a NaN record)
    needLayout: bool                # emit kg_Layout and kg_at
    temps: int                      # GLSL: temporaries made for bool buffer stores

const reserved = [
  "auto", "bool", "break", "case", "char", "class", "const", "constant", "continue",
  "default", "delete", "device", "do", "double", "else", "enum", "extern", "false",
  "float", "for", "fragment", "goto", "half", "if", "inline", "int", "kernel", "long",
  "metal", "namespace", "new", "operator", "precise", "fast", "private", "protected",
  "public", "register", "restrict", "return", "sampler", "short", "signed", "sizeof",
  "static", "struct", "switch", "template", "texture", "this", "thread", "threadgroup",
  "true", "typedef", "uchar", "uint", "ulong", "union", "unsigned", "ushort", "using",
  "vertex", "virtual", "void", "volatile", "while", "result", "NAN", "INFINITY",
  "blockIdx", "blockDim", "threadIdx", "gridDim", "warpSize"]

const glslReserved = [
  # GLSL 4.60's keywords and reserved words that are not C's, MSL's or CUDA's above, and
  # the names the GLSL kernels' `main` declares.
  "active", "atomic_uint", "attribute", "buffer", "centroid", "coherent", "common", "dvec",
  "external", "filter", "flat", "highp", "in", "inout", "input", "interface", "invariant",
  "layout", "lowp", "main", "mediump", "noinline", "noperspective", "out", "output",
  "partition", "patch", "precision", "readonly", "resource", "restrict", "sample",
  "samplerBuffer", "shared", "smooth", "subroutine", "superp", "uniform", "varying",
  "writeonly", "discard", "lowp", "demote", "terminateInvocation", "int8_t", "uint8_t",
  "int16_t", "uint16_t", "int64_t", "uint64_t", "float16_t", "isnan", "isinf",
  # Built-in functions the generated code calls: a parameter of the same name would hide them.
  "abs", "floor", "ceil", "uintBitsToFloat", "floatBitsToUint", "ldexp"]

proc where(g: Gen): string =
  if g.path.len == 0: "" else: " (in " & g.path.join(" -> ") & ")"

proc fail(g: Gen, msg: string, n: NimNode) =
  error("deviceKernel: " & msg & g.where, n)

proc cName(g: Gen, s: NimNode): string =
  ## A C identifier for a Nim symbol; renamed when it would collide with a
  ## C, MSL or CUDA word, the `kg_` prefix the generator uses, or a vector type.
  let name = $s
  for c in name:
    if c notin IdentChars: g.fail("the identifier `" & name & "` is not ASCII", s)
  var vector = false
  for base in ["bool", "char", "uchar", "short", "ushort", "int", "uint", "long",
               "ulong", "half", "float", "double"]:
    if name.startsWith(base) and name.len > base.len and name[base.len] in {'2'..'4'}:
      vector = true
  if g.tgt == tGlsl:
    # GLSL's vector and matrix types (`vec3`, `ivec2`, `mat4`, `dmat2x3`, ...) and its `gl_` names.
    var letters = 0
    while letters < name.len and name[letters] in Letters: inc letters
    if letters < name.len and name[letters] in {'2'..'4'} and
        name.substr(0, letters - 1) in ["vec", "ivec", "uvec", "bvec", "dvec", "mat", "dmat",
          "i8vec", "u8vec", "i16vec", "u16vec", "i64vec", "u64vec", "f16vec", "f32vec", "f64vec"]:
      vector = true
    if name in glslReserved or name.startsWith("gl_"): vector = true
  if name in reserved or name.startsWith("kg_") or name.startsWith("__") or vector:
    "v_" & name
  else: name

proc typeName(t: NimNode): string = t.repr

proc isEnum(t: NimNode): bool =
  t.getTypeImpl.kind == nnkEnumTy

proc isHostMemory(t: NimNode): bool =
  let s = typeName(t)
  s == "string" or s == "cstring" or s.startsWith("seq[") or s.startsWith("ref ") or
    s.startsWith("ptr ") or t.getTypeImpl.kind in {nnkRefTy, nnkPtrTy}

proc scalarKind(g: Gen, t: NimNode, at: NimNode): ScalarKind =
  case typeName(t)
  of "float32": skFloat32
  of "int32": skInt32
  of "uint32": skUInt32
  of "bool": skBool
  of "NanWord": skInt32
  of "NanFlag": skUInt32
  of "float64", "float":
    g.fail("float64 is out of scope in phase 1: Metal has no double", at); skFloat32
  else:
    if isEnum(t): skInt32
    else:
      g.fail("the type `" & typeName(t) & "` has no device scalar " &
        "(phase 1: float32, int32, uint32, bool, enum)", at); skFloat32

proc cType(g: Gen, t: NimNode, at: NimNode): string =
  ## The C type of a scalar, a local or an expression.
  let s = typeName(t)
  if s == "int":
    return (case g.tgt
            of tMetal: "long"
            of tCuda: "long long"
            of tGlsl: "int64_t")
  if s == "Element": return "int"
  if s == "Layout":
    g.fail("a `Layout` is a kernel parameter only (pass it to `at`)", at)
  if isHostMemory(t):
    g.fail("the type `" & s & "` lives in host memory (allocation); " &
      "a device kernel cannot use it", at)
  if isEnum(t):
    for f in t.getTypeImpl:
      if f.kind == nnkSym and (f.intVal < int32.low or f.intVal > int32.high):
        g.fail("the enum `" & s & "` has a value outside int32", at)
    return "int"
  case g.scalarKind(t, at)
  of skFloat32: "float"
  of skInt32: "int"
  of skUInt32: (if g.tgt == tCuda: "unsigned int" else: "uint")
  of skBool: "bool"

proc castTo(g: Gen, ty, inner: string): string =
  ## A conversion: C's cast, GLSL's constructor.
  if g.tgt == tGlsl: "(" & ty & "(" & inner & "))"
  else: "((" & ty & ")(" & inner & "))"

# --- literals ---------------------------------------------------------------

type
  ConstKind = enum ckInt, ckFloat, ckBool
  ConstVal = object
    kind: ConstKind
    i: BiggestInt
    f: float64

proc fold(n: NimNode, ok: var bool): ConstVal =
  ## The value of a literal, a constant or a conversion of one, converted
  ## the way the conversion converts it (a float32 target rounds here).
  ok = true
  case n.kind
  of nnkCharLit..nnkUInt64Lit: ConstVal(kind: ckInt, i: n.intVal)
  of nnkFloatLit..nnkFloat128Lit: ConstVal(kind: ckFloat, f: n.floatVal)
  of nnkSym:
    if n.symKind == nskEnumField:
      if typeName(n.getTypeInst) == "bool": ConstVal(kind: ckBool, i: n.intVal)
      else: ConstVal(kind: ckInt, i: n.intVal)
    elif n.symKind == nskConst:
      let impl = n.getImpl
      if impl.kind == nnkConstDef: fold(impl[2], ok)
      else: (ok = false; ConstVal())
    else: (ok = false; ConstVal())
  of nnkConv, nnkHiddenStdConv, nnkHiddenSubConv:
    let inner = fold(n[^1], ok)
    if not ok: return
    case typeName(n.getTypeInst)
    of "float32":
      let v = if inner.kind == ckFloat: inner.f else: float64(inner.i)
      ConstVal(kind: ckFloat, f: float64(float32(v)))
    of "float64", "float":
      ConstVal(kind: ckFloat, f: if inner.kind == ckFloat: inner.f else: float64(inner.i))
    else:
      if inner.kind == ckFloat: (ok = false; ConstVal())
      else: inner
  else: (ok = false; ConstVal())

proc litText(g: Gen, v: ConstVal, t: NimNode, at: NimNode): string =
  let ty = typeName(t)
  if ty == "bool" or v.kind == ckBool:
    return (if v.i != 0: "true" else: "false")
  if ty == "float32":
    let f = float32(if v.kind == ckFloat: v.f else: float64(v.i))
    # NVRTC compiles without headers, so CUDA spells the special values by their bits;
    # GLSL has no names for them.
    if f != f:
      return (case g.tgt
              of tMetal: "NAN"
              of tCuda: "__int_as_float(0x7fc00000)"
              of tGlsl: "uintBitsToFloat(0x7fc00000u)")
    if f == Inf:
      return (case g.tgt
              of tMetal: "INFINITY"
              of tCuda: "__int_as_float(0x7f800000)"
              of tGlsl: "uintBitsToFloat(0x7f800000u)")
    if f == NegInf:
      return (case g.tgt
              of tMetal: "(-INFINITY)"
              of tCuda: "(-__int_as_float(0x7f800000))"
              of tGlsl: "(-uintBitsToFloat(0x7f800000u))")
    # 9 significant digits round-trip a float32.
    return "(" & formatFloat(float64(f), ffScientific, 8) & "f)"
  discard g.cType(t, at)   # rejects float64 and host types
  if v.kind == ckFloat: g.fail("a float literal converted to `" & ty & "`", at)
  let digits = $v.i
  let suffix =
    if ty == "uint32": "u"
    elif ty == "int": (if g.tgt == tGlsl: "l" else: "LL")
    else: ""
  "(" & digits & suffix & ")"

# --- expressions ------------------------------------------------------------

proc emitExpr(g: var Gen, n: NimNode): string
proc emitStmt(g: var Gen, n: NimNode, ind: string, res: var string)
proc emitInto(g: var Gen, n: NimNode, target, ind: string, res: var string)
proc helperName(g: var Gen, callee: NimNode, at: NimNode): string

proc unwrap(n: NimNode): NimNode =
  ## A statement list expression with no statements is its value.
  result = n
  while result.kind == nnkStmtListExpr:
    var empty = true
    for k in 0 ..< result.len - 1:
      if result[k].kind notin {nnkEmpty, nnkCommentStmt}: empty = false
    if not empty: break
    result = result[^1]

proc isSimple(n: NimNode): bool =
  ## An expression C can write as an expression (`if` becomes `?:`).
  let n = unwrap(n)
  case n.kind
  of nnkCaseStmt, nnkStmtListExpr, nnkBlockExpr, nnkBlockStmt: false
  of nnkIfExpr, nnkIfStmt:
    if n[^1].kind != nnkElse: return false
    for b in n:
      for c in b:
        if not isSimple(c): return false
    true
  else:
    for c in n:
      if not isSimple(c): return false
    true

proc isRoutineSym(n: NimNode): bool =
  n.kind == nnkSym and n.symKind in {nskProc, nskFunc, nskMethod, nskIterator, nskConverter}

proc offence(callee: NimNode): string =
  ## Why a routine cannot run on a device, from its (possibly inferred)
  ## effects; "" when it can.
  var why: seq[string]
  let raises = getRaisesList(callee)
  if raises.len > 0:
    var names: seq[string]
    for r in raises: names.add r.repr
    why.add "can raise " & names.join(", ")
  let tags = getTagsList(callee)
  if tags.len > 0:
    var names: seq[string]
    for t in tags: names.add t.repr
    why.add "has the effect " & names.join(", ")
  if not hasNoSideEffects(callee):
    why.add "has side effects"
  why.join("; ")

proc routineKey(callee: NimNode): string =
  ## Identifies one routine instance. `signatureHash` alone is not enough:
  ## system's `min(x, y: float32)` and `max(x, y: float32)` share it [measured].
  $callee & ":" & callee.getTypeInst.repr & "@" & callee.getImpl.lineInfo

proc culprit(callee: NimNode, seen: var HashSet[string]): seq[string] =
  ## The chain of calls inside `callee` that carries its offence, innermost last.
  let key = routineKey(callee)
  if key in seen: return
  seen.incl key
  let impl = callee.getImpl
  if impl.kind notin RoutineNodes or impl.body.kind == nnkEmpty: return
  var found: seq[string]
  proc walk(n: NimNode) =
    if found.len > 0: return
    if n.kind in CallNodes and isRoutineSym(n[0]) and offence(n[0]) != "":
      found = @[$n[0]] & culprit(n[0], seen)
      return
    for c in n: walk(c)
  walk(impl.body)
  found

proc checkCallee(g: Gen, callee, at: NimNode) =
  let why = offence(callee)
  if why != "":
    var seen: HashSet[string]
    let chain = culprit(callee, seen)
    let via = if chain.len > 0: " via " & chain.join(" -> ") else: ""
    g.fail("`" & $callee & "`" & via & " " & why & "; a device kernel cannot call it", at)
  let ty = callee.getTypeInst
  if ty.kind == nnkProcTy:
    let formal = ty[0]
    if formal[0].kind != nnkEmpty and isHostMemory(formal[0]):
      g.fail("`" & $callee & "` returns `" & typeName(formal[0]) &
        "`, which allocates host memory; a device kernel cannot call it", at)
    for k in 1 ..< formal.len:
      if isHostMemory(formal[k][^2]):
        g.fail("`" & $callee & "` takes `" & typeName(formal[k][^2]) &
          "`, which lives in host memory; a device kernel cannot call it", at)

proc mathName(g: Gen, name: string): string =
  ## CT-4: functions with a published error bound, never the fast variants.
  case g.tgt
  of tMetal:
    case name
    of "exp": "metal::precise::exp"
    of "ln": "metal::precise::log"
    of "tanh": "metal::precise::tanh"
    of "sqrt": "metal::precise::sqrt"
    of "abs": "metal::precise::abs"
    of "copySign": "metal::copysign"
    of "floor": "metal::precise::floor"
    of "ceil": "metal::precise::ceil"
    else: ""
  of tCuda:
    case name
    of "exp": "expf"
    of "ln": "logf"
    of "tanh": "tanhf"
    of "sqrt": "sqrtf"
    of "abs": "fabsf"
    of "copySign": "copysignf"
    of "floor": "floorf"
    of "ceil": "ceilf"
    else: ""
  of tGlsl:
    # GLSL's division and square root are not correctly rounded and its exp, log and tanh
    # bounds are the Vulkan spec's; `glslPrelude` defines these.
    case name
    of "exp": "kg_exp"
    of "ln": "kg_log"
    of "tanh": "kg_tanh"
    of "sqrt": "kg_sqrt"
    of "abs": "abs"
    of "copySign": "kg_copysign"
    of "floor": "floor"
    of "ceil": "ceil"
    else: ""

proc sameRoutine(callee, bound: NimNode): bool =
  ## `callee` is `bound`, or an instance of the generic `bound` (system's
  ## `abs[T]`, math's `copySign[T]`). No macro API maps an instance to its
  ## generic; an instance's `getImpl` is the generic's declaration, so the two
  ## declarations' places are compared.
  if callee == bound: return true
  let a = callee.getImpl
  let b = bound.getImpl
  a.kind in RoutineNodes and b.kind in RoutineNodes and b[2].kind != nnkEmpty and
    a.lineInfo == b.lineInfo

proc among(callee, choices: NimNode): bool =
  if choices.kind == nnkSym: return sameRoutine(callee, choices)
  for c in choices:
    if sameRoutine(callee, c): return true
  false

proc builtin(callee: NimNode): string =
  ## The name of a system operator or a table function when `callee` is that
  ## very symbol (identity, not spelling: a user's own `exp` is not math's).
  let name = $callee
  let hit =
    case name
    of "+": among(callee, bindSym("+", brClosed))
    of "-": among(callee, bindSym("-", brClosed))
    of "*": among(callee, bindSym("*", brClosed))
    of "/": among(callee, bindSym("/", brClosed))
    of "<": among(callee, bindSym("<", brClosed))
    of "<=": among(callee, bindSym("<=", brClosed))
    of "==": among(callee, bindSym("==", brClosed))
    of "div": among(callee, bindSym("div", brClosed))
    of "mod": among(callee, bindSym("mod", brClosed))
    of "not": among(callee, bindSym("not", brClosed))
    of "and": among(callee, bindSym("and", brClosed))
    of "or": among(callee, bindSym("or", brClosed))
    of "xor": among(callee, bindSym("xor", brClosed))
    of "exp": among(callee, bindSym("exp", brClosed))
    of "ln": among(callee, bindSym("ln", brClosed))
    of "tanh": among(callee, bindSym("tanh", brClosed))
    of "sqrt": among(callee, bindSym("sqrt", brClosed))
    of "abs": among(callee, bindSym("abs", brClosed))
    of "copySign": among(callee, bindSym("copySign", brClosed))
    of "floor": among(callee, bindSym("floor", brClosed))
    of "ceil": among(callee, bindSym("ceil", brClosed))
    else: false
  if hit: name else: ""

proc emitCall(g: var Gen, n: NimNode): string =
  let callee = n[0]
  if not isRoutineSym(callee):
    g.fail("a call through `" & callee.repr & "` (only direct calls of procs)", n)
  if among(callee, bindSym("at", brClosed)):
    g.needLayout = true
    return "kg_at(" & g.emitExpr(n[1]) & ", " & g.emitExpr(n[2]) & ")"
  if among(callee, bindSym("readNoting", brClosed)):
    g.needRead = true
    return "kg_read(" & g.emitExpr(n[1]) & ", " & g.emitExpr(n[2]) & ")"
  let name = builtin(callee)
  let isMath = name != "" and n.len >= 2 and typeName(n[1].getTypeInst) == "float32" and
    g.mathName(name) != ""
  if name == "":
    # Effects before arguments, so the message names the call.
    g.checkCallee(callee, n)
  var args: seq[string]
  for k in 1 ..< n.len: args.add g.emitExpr(n[k])
  if isMath: return g.mathName(name) & "(" & args.join(", ") & ")"
  if g.tgt == tGlsl and name in ["<", "<=", "=="] and args.len == 2 and
      typeName(n[1].getTypeInst) == "float32":
    # IEEE's comparisons in integers (`glslPrelude`): Mali's driver turns a select on a float
    # comparison into max or min and loses the sign of a zero, SignedZeroInfNanPreserve
    # notwithstanding [measured 2026-12-16, Pixel 6: relu(-0) gave +0, also with the select
    # made on the bits]. With no float comparison there is nothing to turn into max.
    let fn = case name
             of "<": "kg_lt"
             of "<=": "kg_le"
             else: "kg_eq"
    return fn & "(" & args[0] & ", " & args[1] & ")"
  case name
  of "/":
    if g.tgt == tGlsl and args.len == 2: return "kg_div(" & args[0] & ", " & args[1] & ")"
    if args.len == 2: return "(" & args[0] & " / " & args[1] & ")"
  of "+", "-", "*", "<", "<=", "==":
    if args.len == 2: return "(" & args[0] & " " & name & " " & args[1] & ")"
    if args.len == 1 and name == "-": return "(-" & args[0] & ")"
    if args.len == 1 and name == "+": return args[0]
  of "div": return "(" & args[0] & " / " & args[1] & ")"
  of "mod":
    # GLSL's % on negative operands is undefined; kg_rem truncates as C and Nim do.
    if g.tgt == tGlsl: return "kg_rem(" & args[0] & ", " & args[1] & ")"
    return "(" & args[0] & " % " & args[1] & ")"
  of "not":
    if typeName(n.getTypeInst) == "bool": return "(!" & args[0] & ")"
  of "and":
    if typeName(n.getTypeInst) == "bool": return "(" & args[0] & " && " & args[1] & ")"
  of "or":
    if typeName(n.getTypeInst) == "bool": return "(" & args[0] & " || " & args[1] & ")"
  of "xor":
    if typeName(n.getTypeInst) == "bool": return "(" & args[0] & " != " & args[1] & ")"
  else: discard
  let impl = callee.getImpl
  if impl.kind notin RoutineNodes or impl.body.kind == nnkEmpty:
    g.fail("`" & $callee & "` is not a device function: " &
      "it has no Nim body and no entry in the function table", n)
  g.helperName(callee, n) & "(" & args.join(", ") & ")"

proc elementRef(g: Gen, base, index: string): string =
  ## One element of a buffer: a pointer indexed in C, a buffer reference's array in GLSL.
  if g.tgt == tGlsl: base & ".v[" & index & "]" else: base & "[" & index & "]"

proc isBoolElement(g: Gen, n: NimNode): bool =
  ## A GLSL store into a bool buffer, whose elements are bytes.
  g.tgt == tGlsl and n.kind == nnkBracketExpr and typeName(n.getTypeInst) == "bool"

proc emitExpr(g: var Gen, n: NimNode): string =
  let n = unwrap(n)
  if n.kind in {nnkConv, nnkHiddenStdConv, nnkHiddenSubConv} and
      typeName(n.getTypeInst) in ["Element", "ThreadIndex"]:
    # Checked before folding, so `Element(3)` is refused too.
    g.fail("an `" & typeName(n.getTypeInst) & "` made by conversion; index with a " &
      "`ThreadIndex` or `Layout.at`", n)
  var ok = false
  let v = fold(n, ok)
  if ok: return g.litText(v, n.getTypeInst, n)
  case n.kind
  of nnkSym:
    case n.symKind
    of nskParam, nskLet, nskVar, nskTemp: g.cName(n)
    of nskResult: "result"
    else:
      g.fail("the symbol `" & $n & "` (" & $n.symKind & ") cannot be used in a kernel", n); ""
  of nnkHiddenDeref, nnkHiddenAddr, nnkDerefExpr: g.emitExpr(n[0])
  of nnkPar: "(" & g.emitExpr(n[0]) & ")"
  of nnkConv, nnkHiddenStdConv, nnkHiddenSubConv:
    let target = n.getTypeInst
    let source = n[^1].getTypeInst
    if typeName(source) == "ThreadIndex" and typeName(target) == "int":
      return g.castTo(g.cType(target, n), g.emitExpr(n[^1]))
    let tc = g.cType(target, n)
    let inner = g.emitExpr(n[^1])
    if tc == g.cType(source, n[^1]): inner
    else: g.castTo(tc, inner)
  of nnkBracketExpr:
    let base = n[0]
    let baseType = typeName(base.getTypeInst)
    if not (baseType.startsWith("openArray[") or baseType.startsWith("var openArray[")):
      g.fail("indexing `" & baseType & "` (only openArray parameters)", n)
    let index = n[1]
    if index.kind == nnkConv and index[^1].kind in {nnkConv, nnkHiddenStdConv, nnkHiddenSubConv}:
      g.fail("an `" & typeName(index[^1].getTypeInst) & "` made by conversion; index with a " &
        "`ThreadIndex` or `Layout.at`", n)
    if index.kind != nnkConv or typeName(index[^1].getTypeInst) notin ["ThreadIndex", "Element"]:
      g.fail("an index of type `" & typeName(index.getTypeInst) & "`; index with a `ThreadIndex` " &
        "or `Layout.at`", n)
    # The index without the `[]` templates' `int(...)`: a position fits 32 bits (`Layout` is
    # int32), and the device's address arithmetic stays 32-bit as in the hand-written kernels.
    let element = g.elementRef(g.emitExpr(base), g.emitExpr(index[^1]))
    if g.tgt == tGlsl and typeName(n.getTypeInst) == "bool":
      "(" & element & " != uint8_t(0))"   # a bool buffer holds bytes (Nim's bool)
    else: element
  of CallNodes - {nnkHiddenCallConv}:
    let call = g.emitCall(n)
    discard g.cType(n.getTypeInst, n)
    call
  of nnkIfExpr, nnkIfStmt:
    if not isSimple(n):
      g.fail("an `if` with statements inside an expression; bind it with `let` first", n)
    var s = ""
    var closing = ""
    for b in n:
      if b.kind == nnkElifBranch or b.kind == nnkElifExpr:
        s.add "(" & g.emitExpr(b[0]) & " ? " & g.emitExpr(b[1]) & " : "
        closing.add ")"
      else:
        s.add g.emitExpr(b[0])
    s & closing
  of nnkCaseStmt, nnkStmtListExpr, nnkBlockExpr:
    g.fail("a `" & ($n.kind).substr(3) & "` inside an expression; " &
      "bind it with `let` first", n); ""
  else:
    g.fail("unsupported expression `" & n.repr & "` (" & $n.kind & ")", n); ""

# --- statements ------------------------------------------------------------

proc zeroOf(cty: string): string =
  case cty
  of "bool": "false"
  of "float": "0.0f"
  else: "0"

proc caseLabels(g: Gen, b: NimNode): seq[string] =
  for k in 0 ..< b.len - 1:
    let lab = b[k]
    if lab.kind == nnkRange:
      var ok1, ok2: bool
      let lo = fold(lab[0], ok1)
      let hi = fold(lab[1], ok2)
      if not (ok1 and ok2): g.fail("a case range with non-constant ends", lab)
      if hi.i - lo.i > 255: g.fail("a case range wider than 256 values", lab)
      for v in lo.i .. hi.i: result.add $v
    else:
      var ok: bool
      let v = fold(lab, ok)
      if not ok or v.kind == ckFloat: g.fail("a case label that is not an integer constant", lab)
      result.add $v.i

proc emitBranches(g: var Gen, n: NimNode, target, ind: string, res: var string) =
  ## `if` / `case` as statements; each branch assigns `target` when it is not "".
  template body(b: NimNode, inner: string) =
    if target == "": g.emitStmt(b, inner, res)
    else: g.emitInto(b, target, inner, res)
  case n.kind
  of nnkIfStmt, nnkIfExpr:
    for k, b in n:
      if b.kind in {nnkElifBranch, nnkElifExpr}:
        res.add ind & (if k == 0: "if (" else: "else if (") & g.emitExpr(b[0]) & ") {\n"
        body(b[1], ind & "  ")
        res.add ind & "}\n"
      else:
        res.add ind & "else {\n"
        body(b[0], ind & "  ")
        res.add ind & "}\n"
  of nnkCaseStmt:
    discard g.cType(n[0].getTypeInst, n[0])
    res.add ind & "switch (" & g.emitExpr(n[0]) & ") {\n"
    for k in 1 ..< n.len:
      let b = n[k]
      if b.kind == nnkOfBranch:
        for lab in g.caseLabels(b): res.add ind & "case " & lab & ":\n"
      else:
        res.add ind & "default:\n"
      res.add ind & "  {\n"
      body(b[^1], ind & "    ")
      res.add ind & "  }\n" & ind & "  break;\n"
    res.add ind & "}\n"
  else: g.fail("internal: not a branch node " & $n.kind, n)

proc emitInto(g: var Gen, n: NimNode, target, ind: string, res: var string) =
  let n = unwrap(n)
  case n.kind
  of nnkIfStmt, nnkIfExpr, nnkCaseStmt:
    if isSimple(n): res.add ind & target & " = " & g.emitExpr(n) & ";\n"
    else: g.emitBranches(n, target, ind, res)
  of nnkStmtListExpr:
    for k in 0 ..< n.len - 1: g.emitStmt(n[k], ind, res)
    g.emitInto(n[^1], target, ind, res)
  else:
    res.add ind & target & " = " & g.emitExpr(n) & ";\n"

proc emitStmt(g: var Gen, n: NimNode, ind: string, res: var string) =
  case n.kind
  of nnkStmtList, nnkStmtListExpr:
    for c in n: g.emitStmt(c, ind, res)
  of nnkEmpty, nnkCommentStmt: discard
  of nnkLetSection, nnkVarSection:
    for d in n:
      if d.kind != nnkIdentDefs or d.len != 3:
        g.fail("a tuple declaration (declare each value with its own `let`)", d)
      let s = d[0]
      # The value first, so a call that allocates is named before its type.
      let init = if d[2].kind != nnkEmpty and isSimple(d[2]): g.emitExpr(d[2]) else: ""
      let cty = g.cType(s.getTypeInst, s)
      let name = g.cName(s)
      if d[2].kind == nnkEmpty:
        res.add ind & cty & " " & name & " = " & zeroOf(cty) & ";\n"
      elif init != "":
        res.add ind & cty & " " & name & " = " & init & ";\n"
      else:
        res.add ind & cty & " " & name & " = " & zeroOf(cty) & ";\n"
        g.emitInto(d[2], name, ind, res)
  of nnkAsgn, nnkFastAsgn:
    if g.isBoolElement(n[0]):
      let element = g.elementRef(g.emitExpr(n[0][0]), g.emitExpr(n[0][1][^1]))
      let tmp = "kg_b" & $g.temps
      inc g.temps
      res.add ind & "bool " & tmp & " = false;\n"
      g.emitInto(n[1], tmp, ind, res)
      res.add ind & element & " = uint8_t(" & tmp & " ? 1u : 0u);\n"
    else:
      g.emitInto(n[1], g.emitExpr(n[0]), ind, res)
  of nnkIfStmt, nnkCaseStmt:
    g.emitBranches(n, "", ind, res)
  of nnkReturnStmt:
    if g.inKernel:
      if n[0].kind != nnkEmpty: g.fail("a kernel returns no value", n)
      res.add ind & "return;\n"
    else:
      if n[0].kind != nnkEmpty: g.emitStmt(n[0], ind, res)
      res.add ind & "return result;\n"
  of CallNodes - {nnkHiddenCallConv}:
    if n[0].kind == nnkSym and among(n[0], bindSym("noteDrop", brClosed)):
      # A plain store of 1 (ND-4): no atomics, no read-modify-write.
      let stored = g.emitExpr(n[4])
      let floatStore = typeName(n[4].getTypeInst) == "float32"
      let word = g.emitExpr(n[2])
      res.add ind & "if (" & g.emitExpr(n[3]) & (if floatStore: " && " & stored & " == " & stored else: "") &
        " && " & word & " >= 0) " & g.elementRef(g.emitExpr(n[1]), word) & " = 1u;\n"
    else:
      g.fail("a call whose value is unused `" & n.repr & "`", n)
  of nnkWhileStmt, nnkForStmt:
    g.fail("loops are out of scope in phase 1 (one thread computes one element)", n)
  of nnkDiscardStmt:
    g.fail("`discard` (a kernel has no use for a discarded value)", n)
  else:
    g.fail("unsupported statement `" & n.repr & "` (" & $n.kind & ")", n)

# --- helpers and kernels ------------------------------------------------------

proc hasValue(n: NimNode): bool =
  ## Whether a statement position holds an expression whose value is the result.
  case n.kind
  of nnkStmtList, nnkAsgn, nnkFastAsgn, nnkLetSection, nnkVarSection, nnkReturnStmt,
     nnkEmpty, nnkCommentStmt, nnkWhileStmt, nnkForStmt, nnkDiscardStmt:
    false
  else:
    let t = n.getTypeInst
    t != nil and t.kind != nnkEmpty and typeName(t) != "void"

proc helperName(g: var Gen, callee: NimNode, at: NimNode): string =
  let key = routineKey(callee)
  if key in g.names: return g.names[key]
  if key in g.visiting: g.fail("`" & $callee & "` is recursive; device code cannot recurse", at)
  g.visiting.incl key
  g.path.add $callee
  let impl = callee.getImpl
  # The instance's own parameter types. For a generic instance `getImpl`
  # returns the generic declaration's parameters (`x: T`), while its body is
  # already the instance's; `getTypeInst` has the instance's signature.
  let formal = callee.getTypeInst[0]
  var names: seq[NimNode]
  for k in 1 ..< impl.params.len:
    for j in 0 ..< impl.params[k].len - 2: names.add impl.params[k][j]
  var types: seq[NimNode]
  for k in 1 ..< formal.len:
    for j in 0 ..< formal[k].len - 2: types.add formal[k][^2]
  if names.len != types.len: g.fail("internal: parameter count of `" & $callee & "`", at)
  if formal[0].kind == nnkEmpty: g.fail("a helper that returns nothing", at)
  var ps: seq[string]
  for k in 0 ..< names.len:
    if types[k].kind == nnkVarTy: g.fail("a `var` parameter in a helper", names[k])
    ps.add g.cType(types[k], names[k]) & " " & g.cName(names[k])
  let ret = g.cType(formal[0], at)
  var body = ""
  let saved = g.inKernel
  g.inKernel = false
  # A body may end in its value (`if y <= x: x else: y`) instead of
  # assigning `result`.
  let whole = impl.body
  let last = if whole.kind == nnkStmtList and whole.len > 0: whole[^1] else: whole
  if whole.kind == nnkStmtList:
    for k in 0 ..< whole.len - 1: g.emitStmt(whole[k], "  ", body)
  if hasValue(last): g.emitInto(last, "result", "  ", body)
  else: g.emitStmt(last, "  ", body)
  g.inKernel = saved
  var cname = "kg_" & $callee
  var n = 2
  while cname in g.used:
    cname = "kg_" & $callee & "_" & $n
    inc n
  g.used.incl cname
  let prefix = case g.tgt
               of tMetal: "inline "
               of tCuda: "__device__ inline "
               of tGlsl: ""
  g.defs.add prefix & ret & " " & cname & "(" & ps.join(", ") & ") {\n" &
    "  " & ret & " result = " & zeroOf(ret) & ";\n" & body & "  return result;\n}\n\n"
  g.names[key] = cname
  g.visiting.excl key
  discard g.path.pop
  cname

proc kernelParams(g: Gen, p: NimNode): (seq[KernelParam], NimNode) =
  ## The host-visible parameters and the ThreadIndex parameter.
  var params: seq[KernelParam]
  var index: NimNode = nil
  let formal = p.params
  if formal[0].kind != nnkEmpty:
    g.fail("a kernel proc returns nothing; write results into a `var openArray`", p)
  var hasIndex = false
  for k in 1 ..< formal.len:
    if typeName(formal[k][^2]) == "ThreadIndex": hasIndex = true
  if not hasIndex:
    g.fail("a kernel proc needs one `ThreadIndex` parameter (the element this thread computes)", p)
  for k in 1 ..< formal.len:
    for j in 0 ..< formal[k].len - 2:
      let s = formal[k][j]
      let t = s.getTypeInst
      let tn = typeName(t)
      if tn == "ThreadIndex":
        if index != nil: g.fail("a second ThreadIndex parameter `" & $s & "`", s)
        index = s
      elif tn == "Layout":
        params.add KernelParam(name: $s, kind: pkLayout, elem: skInt32, nimType: tn,
          slot: params.len)
      elif t.kind == nnkVarTy or tn.startsWith("openArray["):
        let inner = if t.kind == nnkVarTy: t[0] else: t
        if inner.kind != nnkBracketExpr or typeName(inner[0]) != "openArray":
          g.fail("the parameter `" & $s & "` is `var " & typeName(inner) &
            "`; only `var openArray[...]` can be written", s)
        let kind = if typeName(inner[1]) == "NanFlag": pkNanRecord else: pkBuffer
        params.add KernelParam(name: $s, kind: kind, elem: g.scalarKind(inner[1], s),
          nimType: typeName(inner[1]), writable: t.kind == nnkVarTy, slot: params.len)
      else:
        params.add KernelParam(name: $s, kind: (if tn == "NanWord": pkNanWord else: pkScalar),
          elem: g.scalarKind(t, s), nimType: tn, slot: params.len)
  params.add KernelParam(name: "kg_count", kind: pkCount, elem: skUInt32,
    nimType: "uint32", slot: params.len)
  (params, index)

proc elemC(g: Gen, k: ScalarKind): string =
  case k
  of skFloat32: "float"
  of skInt32: "int"
  of skUInt32: (if g.tgt == tCuda: "unsigned int" else: "uint")
  of skBool: "bool"

proc glslBuffer(k: ScalarKind): string =
  ## The prelude's buffer reference type of a buffer's elements.
  case k
  of skFloat32: "kg_F32"
  of skInt32: "kg_I32"
  of skUInt32: "kg_U32"
  of skBool: "kg_U8"

proc kernelText(g: var Gen, p: NimNode): (string, seq[KernelParam]) =
  ## One kernel's function; its helpers go to `g.defs`, its needs to `g.need*`.
  g.inKernel = true
  g.path = @[$p.name]
  let (params, index) = g.kernelParams(p)
  var body = ""
  g.emitStmt(p.body, "  ", body)
  let idx = g.cName(index)
  var sig: seq[string]
  var locals = ""   # GLSL: the parameters read out of the argument block
  var formalNames: Table[string, NimNode]
  for k in 1 ..< p.params.len:
    for j in 0 ..< p.params[k].len - 2: formalNames[$p.params[k][j]] = p.params[k][j]
  for prm in params:
    let ty = g.elemC(prm.elem)
    let name = if prm.kind == pkCount: "kg_count" else: g.cName(formalNames[prm.name])
    case g.tgt
    of tMetal:
      let decl =
        case prm.kind
        of pkBuffer, pkNanRecord: "device " & (if prm.writable: "" else: "const ") & ty & "* " & name
        of pkScalar, pkCount, pkNanWord: "constant " & ty & "& " & name
        of pkLayout: "constant kg_Layout& " & name
      sig.add decl & " [[buffer(" & $prm.slot & ")]]"
    of tCuda:
      sig.add(
        case prm.kind
        of pkBuffer, pkNanRecord: (if prm.writable: "" else: "const ") & ty & "* " & name
        of pkScalar, pkCount, pkNanWord: ty & " " & name
        of pkLayout: "kg_Layout " & name)
    of tGlsl:
      # The argument block holds C's bytes (scalar layout): a buffer is its device address,
      # a bool one byte.
      case prm.kind
      of pkBuffer, pkNanRecord:
        sig.add "uint64_t " & name
        locals.add "  " & glslBuffer(prm.elem) & " " & name & " = " & glslBuffer(prm.elem) &
          "(kg_A." & name & ");\n"
      of pkScalar, pkNanWord:
        if prm.elem == skBool:
          sig.add "uint8_t " & name
          locals.add "  bool " & name & " = kg_A." & name & " != uint8_t(0);\n"
        else:
          sig.add ty & " " & name
          locals.add "  " & ty & " " & name & " = kg_A." & name & ";\n"
      of pkCount: sig.add ty & " " & name
      of pkLayout:
        sig.add "kg_Layout " & name
        locals.add "  kg_Layout " & name & " = kg_A." & name & ";\n"
  var text = ""
  case g.tgt
  of tMetal:
    sig.add "uint " & idx & " [[thread_position_in_grid]]"
    text.add "kernel void " & $p.name & "(" & sig.join(",\n    ") & ") {\n" &
      "  if (" & idx & " >= kg_count) return;\n" & body & "}\n"
  of tCuda:
    text.add "extern \"C\" __global__ void " & $p.name & "(" & sig.join(",\n    ") & ") {\n" &
      "  unsigned int " & idx & " = blockIdx.x * blockDim.x + threadIdx.x;\n" &
      "  if (" & idx & " >= kg_count) return;\n" & body & "}\n"
  of tGlsl:
    # One entry point per compilation (`main`): the host writes the arguments, in `params`'
    # order, into memory it pushes the address of as the one push constant.
    text.add "layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer kg_Args {\n  " &
      sig.join(";\n  ") & ";\n};\n" &
      "layout(push_constant, scalar) uniform kg_PushConstants { kg_Args args; } kg_pc;\n" &
      "void main() {\n" &
      "  kg_Args kg_A = kg_pc.args;\n" &
      "  uint " & idx & " = kg_globalId();\n" &
      "  if (" & idx & " >= kg_A.kg_count) return;\n" & locals & body & "}\n"
  (text, params)

const glslHeader* = """// Compile to SPIR-V with every float add, subtract, multiply and divide decorated
// NoContraction (CT-7: GLSL has no switch for it), with -DLOCAL_SIZE=<threads>.
#version 460
#extension GL_EXT_spirv_intrinsics : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_8bit_storage : require

// SignedZeroInfNanPreserve for 32-bit floats: without it a driver may assume no NaN or Inf.
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4466], 4461, 32);

#ifndef LOCAL_SIZE
#define LOCAL_SIZE 256
#endif
layout(local_size_x = LOCAL_SIZE) in;
"""
  ## The start of a standalone GLSL kernel (`<name>Glsl`): the version, the extensions the
  ## kernels and `glslPrelude` use, the float controls CT-7 needs and the workgroup size.

const glslPrelude* = """// nim-kernel-gen's GLSL definitions.

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer kg_F32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer kg_I32 { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer kg_U32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer kg_U8 { uint8_t v[]; };

struct kg_Layout { int rank; int offset; int dims[6]; int strides[6]; };

int kg_at(kg_Layout l, uint i) {
  int off = l.offset;
  uint r = i;
  for (int k = l.rank - 1; k >= 0; --k) {
    uint dim = uint(l.dims[k]);
    off += int(r % dim) * l.strides[k];
    r /= dim;
  }
  return off;
}

// The thread's index over a one-dimensional launch, which the host may spread over x and y
// when it has more groups than the device takes in x.
uint kg_globalId() {
  return (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * gl_WorkGroupSize.x +
         gl_LocalInvocationID.x;
}

// Vulkan allows 2.5 ulp for x / y and derives sqrt from inversesqrt, while CT-7 asks for the
// correctly rounded results (the CPU's). kg_div and kg_sqrt compute them in integers: the
// operands' significands as 24-bit integers, the quotient or root by 64-bit integer arithmetic,
// rounded to nearest even once, by the remainder, and the result's bits put together directly.
// Zeros, infinities and NaN are told apart by their bits. No hardware division, ldexp or fma is
// used: Mali divides Inf by the largest float into NaN, and ldexp rounds a subnormal quotient a
// second time.

// The finite nonzero magnitude with bits u as m * 2^p, m in [2^23, 2^24).
void kg_significand(uint u, out uint m, out int p) {
  int e = int(u >> 23);
  m = u & 0x7FFFFFu;
  if (e == 0) {
    p = -149;
    while (m < 0x800000u) { m <<= 1; p -= 1; }
  } else {
    m |= 0x800000u;
    p = e - 150;
  }
}

float kg_div(float a, float b) {
  uint ua = floatBitsToUint(a);
  uint ub = floatBitsToUint(b);
  uint sign = (ua ^ ub) & 0x80000000u;
  uint xa = ua & 0x7FFFFFFFu;
  uint xb = ub & 0x7FFFFFFFu;
  if (xa > 0x7F800000u || xb > 0x7F800000u) return uintBitsToFloat(0x7FC00000u);
  if (xa == 0x7F800000u) return uintBitsToFloat(xb == 0x7F800000u ? 0x7FC00000u : (sign | 0x7F800000u));
  if (xb == 0x7F800000u) return uintBitsToFloat(sign);
  if (xb == 0u) return uintBitsToFloat(xa == 0u ? 0x7FC00000u : (sign | 0x7F800000u));
  if (xa == 0u) return uintBitsToFloat(sign);
  uint ma, mb;
  int pa, pb;
  kg_significand(xa, ma, pa);
  kg_significand(xb, mb, pb);
  // a / b = ((ma << s) / mb) * 2^(pa - pb - s), the quotient in [2^23, 2^24); e is the
  // biased exponent it has as a normal float.
  int s = ma >= mb ? 23 : 24;
  int e = pa - pb - s + 150;
  // A subnormal result keeps 1 - e bits fewer, so the quotient is taken by mb << shift and
  // rounded once. From a shift of 25 on, it rounds to zero.
  int shift = e >= 1 ? 0 : min(1 - e, 26);
  uint64_t num = uint64_t(ma) << s;
  uint64_t den = uint64_t(mb) << shift;
  uint64_t q = num / den;
  uint64_t r = num - q * den;
  if (2ul * r > den || (2ul * r == den && (q & 1ul) == 1ul)) q += 1ul;
  // A subnormal's bits are its significand; one rounded up to 2^23 is the least normal.
  if (shift > 0) return uintBitsToFloat(sign | uint(q));
  if (q == 0x1000000ul) { q = 0x800000ul; e += 1; }
  if (e >= 255) return uintBitsToFloat(sign | 0x7F800000u);
  return uintBitsToFloat(sign | (uint(e) << 23) | (uint(q) & 0x7FFFFFu));
}

float kg_sqrt(float x) {
  uint u = floatBitsToUint(x);
  if (u == 0u || u == 0x80000000u || u == 0x7F800000u) return x;   // +-0, +Inf
  if (u > 0x7F800000u) return uintBitsToFloat(0x7FC00000u);          // NaN, negative
  uint m;
  int p;
  kg_significand(u, m, p);
  // x = X * 2^(p - s) with X = m << s in [2^46, 2^48) and p - s even, so the root is
  // sqrt(X) * 2^((p - s) / 2) with sqrt(X) in [2^23, 2^24]: always a normal float.
  int s = ((p - 23) & 1) == 0 ? 23 : 24;
  uint64_t big = uint64_t(m) << s;
  int e = (p - s) / 2 + 150;
  uint64_t r = uint64_t(sqrt(float(big)));   // within a few units of the root
  // The rounded root R satisfies (2R - 1)^2 < 4X < (2R + 1)^2 (4X is even, never equal).
  uint64_t four = big << 2;
  while ((2ul * r + 1ul) * (2ul * r + 1ul) < four) r += 1ul;
  while (r > 0ul && (2ul * r - 1ul) * (2ul * r - 1ul) > four) r -= 1ul;
  if (r == 0x1000000ul) { r = 0x800000ul; e += 1; }
  return uintBitsToFloat((uint(e) << 23) | (uint(r) & 0x7FFFFFu));
}

// exp, log and tanh in float32 arithmetic, after Cephes' expf, logf and tanhf (Stephen L.
// Moshier): Mali's own are up to 12 ulp from the true value, outside CT-9's 4 and 5
// [measured 2026-12-16, Pixel 6]. Every add and multiply is correctly rounded in Vulkan and
// none is fused (CT-7), which is what Cephes assumes; the special values come from the bits and
// a power of two is scaled in through the bits.

// 2^n for n in [-126, 127].
float kg_pow2(int n) { return uintBitsToFloat(uint(n + 127) << 23); }

// z * 2^n for z in [0.5, 2), n in [-152, 129]: one rounding, in the last multiply.
float kg_scale(float z, int n) {
  if (n > 127) return (z * kg_pow2(127)) * kg_pow2(n - 127);
  if (n < -126) return (z * kg_pow2(n + 100)) * kg_pow2(-100);
  return z * kg_pow2(n);
}

float kg_exp(float x) {
  if ((floatBitsToUint(x) & 0x7FFFFFFFu) > 0x7F800000u) return x;   // NaN
  if (x > 89.0) return uintBitsToFloat(0x7F800000u);
  if (x < -104.0) return 0.0;
  // x = n ln 2 + r, |r| <= ln 2 / 2, with ln 2 in two parts so that n * C1 is exact.
  float z = floor(1.44269504088896341 * x + 0.5);
  int n = int(z);
  float r = (x - z * 0.693359375) - z * -2.12194440e-4;
  float r2 = r * r;
  float p = (((((1.9875691500e-4 * r + 1.3981999507e-3) * r + 8.3334519073e-3) * r +
              4.1665795894e-2) * r + 1.6666665459e-1) * r + 5.0000001201e-1) * r2 + r + 1.0;
  return kg_scale(p, n);
}

float kg_log(float x) {
  uint u = floatBitsToUint(x);
  if ((u & 0x7FFFFFFFu) == 0u) return uintBitsToFloat(0xFF800000u);   // +-0: -Inf
  if (u > 0x7F800000u) return uintBitsToFloat(0x7FC00000u);            // NaN, negative
  if (u == 0x7F800000u) return x;                                      // +Inf
  uint m;
  int p;
  kg_significand(u, m, p);
  // x = f * 2^e with f = m * 2^-24 in [0.5, 1), then f in [sqrt(1/2), sqrt(2)) - 1.
  float f = uintBitsToFloat((m & 0x7FFFFFu) | (126u << 23));
  int e = p + 24;
  if (f < 0.707106781186547524) {
    e -= 1;
    f = (f + f) - 1.0;
  } else {
    f = f - 1.0;
  }
  float z = f * f;
  float y = ((((((((7.0376836292e-2 * f - 1.1514610310e-1) * f + 1.1676998740e-1) * f -
              1.2420140846e-1) * f + 1.4249322787e-1) * f - 1.6668057665e-1) * f +
              2.0000714765e-1) * f - 2.4999993993e-1) * f + 3.3333331174e-1) * f * z;
  float fe = float(e);
  y = y + -2.12194440e-4 * fe;
  y = y + -0.5 * z;
  float r = f + y;
  return r + 0.693359375 * fe;
}

float kg_tanh(float x) {
  uint u = floatBitsToUint(x);
  uint a = u & 0x7FFFFFFFu;
  if (a > 0x7F800000u) return x;                                        // NaN
  float sign = (u & 0x80000000u) != 0u ? -1.0 : 1.0;
  float z = uintBitsToFloat(a);
  if (z > 44.3614195558365) return sign;                                // tanh is 1 in float32
  if (z >= 0.625) {
    float s = kg_exp(z + z);
    return sign * (1.0 - kg_div(2.0, s + 1.0));
  }
  if (a == 0u) return x;                                                // +-0
  float s = x * x;
  return ((((-5.70498872745e-3 * s + 2.06390887954e-2) * s - 5.37397155531e-2) * s +
           1.33314422036e-1) * s - 3.33332819422e-1) * s * x + x;
}

// IEEE's <, <= and == on floats, computed on the bits: -0 equals +0, NaN compares false.
// The generated code compares floats only through these (see emitCall).
bool kg_isnan(uint u) { return (u & 0x7FFFFFFFu) > 0x7F800000u; }
int kg_order(uint u) { return (u & 0x80000000u) != 0u ? -int(u & 0x7FFFFFFFu) : int(u); }
bool kg_lt(float a, float b) {
  uint ua = floatBitsToUint(a);
  uint ub = floatBitsToUint(b);
  return !kg_isnan(ua) && !kg_isnan(ub) && kg_order(ua) < kg_order(ub);
}
bool kg_le(float a, float b) {
  uint ua = floatBitsToUint(a);
  uint ub = floatBitsToUint(b);
  return !kg_isnan(ua) && !kg_isnan(ub) && kg_order(ua) <= kg_order(ub);
}
bool kg_eq(float a, float b) {
  uint ua = floatBitsToUint(a);
  uint ub = floatBitsToUint(b);
  return !kg_isnan(ua) && !kg_isnan(ub) && kg_order(ua) == kg_order(ub);
}

float kg_copysign(float x, float s) {
  return uintBitsToFloat((floatBitsToUint(x) & 0x7FFFFFFFu) | (floatBitsToUint(s) & 0x80000000u));
}

// C's and Nim's remainder (the sign of the dividend); GLSL leaves % on negatives undefined.
int kg_rem(int a, int b) { return a - (a / b) * b; }
int64_t kg_rem(int64_t a, int64_t b) { return a - (a / b) * b; }
uint kg_rem(uint a, uint b) { return a % b; }

float kg_read(float v, inout bool seen) {
  seen = seen || (v != v);
  return v;
}
"""
  ## The fixed GLSL definitions every generated kernel and function calls: buffer references
  ## (`kg_F32`, `kg_I32`, `kg_U32`, `kg_U8`), `kg_Layout` and `kg_at`, `kg_globalId`, the correctly
  ## rounded `kg_div` and `kg_sqrt`, `kg_exp`, `kg_log` and `kg_tanh` in float32 arithmetic, the
  ## comparisons `kg_lt`, `kg_le` and `kg_eq` on the bits, `kg_copysign`, `kg_rem` and `kg_read`. A source that takes in `deviceKernels`' or `deviceFunctions`' GLSL puts it
  ## before them, once, after `glslHeader`'s extensions; its own code may call them too.

proc preamble(g: Gen): string =
  ## The fixed device definitions the kernels need, each once. GLSL's are `glslPrelude`.
  if g.tgt == tGlsl: return
  if g.needLayout:
    let (u, lref) = if g.tgt == tMetal: ("uint", "constant kg_Layout&")
                   else: ("unsigned int", "const kg_Layout&")
    result.add "struct kg_Layout { int rank; int offset; int dims[6]; int strides[6]; };\n\n"
    result.add (if g.tgt == tMetal: "inline " else: "__device__ inline ") &
      "int kg_at(" & lref & " l, " & u & " i) {\n" &
      "  int off = l.offset;\n" &
      "  " & u & " r = i;\n" &
      "  for (int k = l.rank - 1; k >= 0; --k) {\n" &
      "    " & u & " dim = (" & u & ")l.dims[k];\n" &
      "    off += (int)(r % dim) * l.strides[k];\n" &
      "    r /= dim;\n" &
      "  }\n" &
      "  return off;\n" &
      "}\n\n"
  if g.needRead:
    result.add (if g.tgt == tMetal: "inline float kg_read(float v, thread bool& seen) {\n"
                else: "__device__ inline float kg_read(float v, bool& seen) {\n") &
      "  seen = seen || (v != v);\n  return v;\n}\n\n"

proc generate(tgt: Target, p: NimNode): (string, seq[KernelParam]) =
  var g = Gen(tgt: tgt)
  let (text, params) = g.kernelText(p)
  var src = "// Generated by nim-kernel-gen from `" & $p.name & "`. Do not edit.\n"
  case tgt
  of tMetal:
    src.add "#include <metal_stdlib>\n" &
      "#pragma METAL fp math_mode(safe)\n" &
      "#pragma METAL fp contract(off)\n\n"
  of tCuda:
    src.add "// Compile without --use_fast_math and with --fmad=false --ftz=false\n" &
      "// --prec-div=true --prec-sqrt=true (CT-7).\n\n"
  of tGlsl:
    src.add glslHeader & "\n" & glslPrelude
  src.add g.preamble & g.defs & text
  (src, params)

# The files whose module called deviceKernelModule().
const ct7Modules = CacheSeq"kernel_gen.ct7Modules"

macro registerCt7Module(file: static string): untyped =
  ct7Modules.add newLit(file)
  result = newEmptyNode()

macro requireCt7Module(file: static string, kernel: static string): untyped =
  ## A kernel inside a proc cannot set CT-7 itself: `localPassC` belongs at
  ## module level, and the compiler asserts it (silently accepted by builds
  ## without assertions). Its module must have called deviceKernelModule().
  for f in ct7Modules:
    if f.strVal == file: return newEmptyNode()
  error("deviceKernel: the kernel `" & kernel & "` is inside a proc; call " &
    "deviceKernelModule() at module level, above it, in its module (it sets " &
    "-ffp-contract=off for the module's C file)")

template deviceKernelModule*() =
  ## Sets CT-7 for this module's C file (`-ffp-contract=off`)
  ## and lets kernels inside procs of this module through. Call it once, at
  ## module level, above the first kernel inside a proc. A kernel at module
  ## level does not need it.
  when compiles((block: return)):
    {.error: "deviceKernelModule: call it at module level, not inside a proc".}
  else:
    when defined(gcc) or defined(clang):
      {.localPassC: "-ffp-contract=off".}
    registerCt7Module(instantiationInfo(fullPaths = true).filename)

macro generateKernel(s: typed): untyped =
  ## The typed half of `deviceKernel`: reads the proc `s` and adds the consts.
  if s.kind != nnkSym:
    error("deviceKernel: the kernel proc's name is overloaded; give it its own name", s)
  let p = s.getImpl
  if p.kind notin {nnkProcDef, nnkFuncDef}:
    error("deviceKernel: put it on a proc", s)
  if p[2].kind != nnkEmpty:
    error("deviceKernel: a generic kernel proc (instantiate a non-generic proc that " &
      "calls the generic helper)", p)
  let (metal, params) = generate(tMetal, p)
  let (cuda, _) = generate(tCuda, p)
  let (glsl, _) = generate(tGlsl, p)
  let name = $p.name
  # The consts follow the proc's export mark: an exported
  # kernel's consts are exported, as every kernel's were before; one without the
  # mark gets consts without it, so it can also sit inside a proc.
  let exported = p[0].kind == nnkPostfix or (p[0].kind == nnkSym and p[0].isExported)
  proc constName(suffix: string): NimNode =
    if exported: postfix(ident(name & suffix), "*") else: ident(name & suffix)
  result = newStmtList()
  # CT-7 on the CPU: clang and gcc fuse `a * b + c` unless told not to.
  # `localPassC` is allowed at module level only; a kernel
  # inside a proc (where `return` compiles) relies on deviceKernelModule().
  # Inside an iterator `return` does not compile either, so such a kernel
  # reaches `localPassC` and the compiler's own check.
  let require = bindSym"requireCt7Module"
  let file = newLit(s.lineInfoObj.filename)
  let kernelName = newLit(name)
  result.add quote do:
    when compiles((block: return)):
      `require`(`file`, `kernelName`)
    else:
      when defined(gcc) or defined(clang):
        {.localPassC: "-ffp-contract=off".}
  result.add newConstStmt(constName("Metal"), newLit(metal))
  result.add newConstStmt(constName("Cuda"), newLit(cuda))
  result.add newConstStmt(constName("Glsl"), newLit(glsl))
  result.add newConstStmt(constName("Params"), newLit(params))

proc functionsSource(tgt: Target, fns: NimNode): string =
  ## The device definitions of the routines in `fns` and of what they call,
  ## callees first. Each listed routine is `kg_<name>`.
  var g = Gen(tgt: tgt)
  for f in fns:
    if f.kind != nnkSym or not isRoutineSym(f):
      error("deviceFunctions: `" & f.repr & "` is not one proc (an overloaded name, " &
        "or not a routine)", f)
    let impl = f.getImpl
    if impl.kind notin RoutineNodes or impl.body.kind == nnkEmpty:
      error("deviceFunctions: `" & $f & "` has no Nim body", f)
    if impl[2].kind != nnkEmpty:
      error("deviceFunctions: `" & $f & "` is generic; list a non-generic proc", f)
    g.checkCallee(f, f)
    let cname = g.helperName(f, f)
    if cname != "kg_" & $f:
      error("deviceFunctions: two routines named `" & $f & "`", f)
  if g.needRead: error("deviceFunctions: internal: a NaN record read in a function", fns)
  g.defs

macro deviceFunctions*(name: untyped, fns: varargs[typed]): untyped =
  ## The consts `<name>Metal`, `<name>Cuda` and `<name>Glsl`: device definitions of the
  ## listed scalar procs (and of the procs they call), each named
  ## `kg_<proc name>`, for a hand-written kernel source to call. Like
  ## `deviceKernel`, it stops a*b + c fusing in this module's C;
  ## call it in the module that defines the procs. The source
  ## that includes them must set the CT-7 settings itself (Metal:
  ## `#pragma METAL fp contract(off)`; CUDA: the NVRTC flags; GLSL: `glslPrelude` before
  ## them and NoContraction on the compiled SPIR-V).
  let metal = functionsSource(tMetal, fns)
  let cuda = functionsSource(tCuda, fns)
  let glsl = functionsSource(tGlsl, fns)
  result = newStmtList()
  # The listed procs run on the CPU too: CT-7 for this module.
  result.add quote do:
    when defined(gcc) or defined(clang):
      {.localPassC: "-ffp-contract=off".}
  result.add newConstStmt(postfix(ident($name & "Metal"), "*"), newLit(metal))
  result.add newConstStmt(postfix(ident($name & "Cuda"), "*"), newLit(cuda))
  result.add newConstStmt(postfix(ident($name & "Glsl"), "*"), newLit(glsl))

proc kernelsSource(tgt: Target, kernels: NimNode): string =
  var g = Gen(tgt: tgt)
  var texts = ""
  for k in kernels:
    if k.kind != nnkSym or k.getImpl.kind notin {nnkProcDef, nnkFuncDef}:
      error("deviceKernels: `" & k.repr & "` is not one kernel proc", k)
    let (text, _) = g.kernelText(k.getImpl)
    if tgt == tGlsl:
      # One entry point per compilation: the source is compiled with -DK_<name>.
      texts.add "#ifdef K_" & $k & "\n" & text & "#endif\n\n"
    else:
      texts.add text & "\n"
  g.preamble & g.defs & texts

macro deviceKernels*(name: untyped, kernels: varargs[typed]): untyped =
  ## The consts `<name>Metal`, `<name>Cuda` and `<name>Glsl`: the listed `deviceKernel` procs
  ## as one source fragment, with the helpers and `kg_Layout`/`kg_at`/`kg_read` each defined
  ## once, and no `#include` or pragma, for a backend's kernel file to take in. The file must
  ## set the CT-7 settings itself. The GLSL fragment leaves `kg_Layout` and the rest to
  ## `glslPrelude`, which the file puts before it, and guards each kernel's `main` with
  ## `#ifdef K_<name>`.
  let metal = kernelsSource(tMetal, kernels)
  let cuda = kernelsSource(tCuda, kernels)
  let glsl = kernelsSource(tGlsl, kernels)
  result = newStmtList()
  result.add newConstStmt(postfix(ident($name & "Metal"), "*"), newLit(metal))
  result.add newConstStmt(postfix(ident($name & "Cuda"), "*"), newLit(cuda))
  result.add newConstStmt(postfix(ident($name & "Glsl"), "*"), newLit(glsl))

proc recordNanDrops(p: NimNode): NimNode =
  ## For a kernel with a NaN record and word: every read of a float32 buffer
  ## goes through `readNoting`, every store to a written buffer is followed by
  ## `noteDrop`. The CPU proc and the device kernels both come from this body.
  var floatBufs, written: seq[string]
  var elemOf: Table[string, NimNode]
  var record, word: NimNode = nil
  for k in 1 ..< p.params.len:
    let defs = p.params[k]
    let t = defs[^2]
    let inner = if t.kind == nnkVarTy: t[0] else: t
    for j in 0 ..< defs.len - 2:
      let name = defs[j].basename
      if inner.kind == nnkBracketExpr and inner[0].eqIdent("openArray"):
        if inner[1].eqIdent("NanFlag"): record = name
        else:
          if inner[1].eqIdent("float32"): floatBufs.add $name
          if t.kind == nnkVarTy:
            written.add $name
            elemOf[$name] = inner[1]
      elif inner.eqIdent("NanWord"): word = name
  if record == nil and word == nil: return p
  if word == nil:
    error("deviceKernel: a kernel with a NaN record (`" & $record &
      "`) needs a `NanWord` parameter (the word it sets)", p)
  if record == nil:
    error("deviceKernel: a `NanWord` parameter (`" & $word &
      "`) needs a `var openArray[NanFlag]` parameter (the record)", p)
  let seen = ident("kgSeen")
  var count = 0
  proc instrument(n: NimNode): NimNode =
    case n.kind
    of nnkAsgn:
      if n[0].kind == nnkBracketExpr and n[0][0].kind == nnkIdent and $n[0][0] in written:
        inc count
        let r = ident("kgStored" & $count)
        let target = nnkBracketExpr.newTree(n[0][0], instrument(n[0][1]))
        result = newStmtList(
          nnkLetSection.newTree(nnkIdentDefs.newTree(r, elemOf[$n[0][0]], instrument(n[1]))),
          newAssignment(target, r),
          newCall(bindSym"noteDrop", record, word, seen, r))
      else:
        result = copyNimNode(n)
        for c in n: result.add instrument(c)
    of nnkBracketExpr:
      if n[0].kind == nnkIdent and $n[0] in floatBufs:
        result = newCall(bindSym"readNoting",
          nnkBracketExpr.newTree(n[0], instrument(n[1])), seen)
      else:
        result = copyNimNode(n)
        for c in n: result.add instrument(c)
    else:
      result = copyNimNode(n)
      for c in n: result.add instrument(c)
  result = copyNimTree(p)
  result.body = newStmtList(
    nnkVarSection.newTree(nnkIdentDefs.newTree(seen, newEmptyNode(), newLit(false))),
    instrument(p.body))

macro deviceKernel*(p: untyped): untyped =
  ## Keeps the proc for the CPU and adds the consts `<name>Metal`,
  ## `<name>Cuda` (kernel source) and `<name>Params` (argument list). They are
  ## exported when the proc is (`proc name*`); a kernel without the mark gets
  ## consts without it and can be declared inside a proc.
  ## A kernel that takes a `var openArray[NanFlag]` and a `NanWord` also
  ## records dropped NaN, on the CPU and on the devices alike (see `NanFlag`).
  if p.kind notin {nnkProcDef, nnkFuncDef}:
    error("deviceKernel: put it on a proc", p)
  result = newStmtList(recordNanDrops(p), newCall(bindSym"generateKernel", p.name.basename))
