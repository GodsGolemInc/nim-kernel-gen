## nim-kernel-gen: one typed Nim proc becomes the CPU proc it already is,
## plus the Metal and CUDA source of the same body as a device kernel.
##
## ```nim
## proc axpy(a: float32, x: openArray[float32], y: var openArray[float32],
##           i: ThreadIndex) {.deviceKernel.} =
##   y[i] = a * x[i] + y[i]
## ```
##
## adds `axpyMetal`, `axpyCuda` (source strings) and `axpyParams` (the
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
  Target = enum tMetal, tCuda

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
    return (if g.tgt == tMetal: "long" else: "long long")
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
  of skUInt32: (if g.tgt == tMetal: "uint" else: "unsigned int")
  of skBool: "bool"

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
    # NVRTC compiles without headers, so CUDA spells the special values by their bits.
    if f != f: return (if g.tgt == tMetal: "NAN" else: "__int_as_float(0x7fc00000)")
    if f == Inf: return (if g.tgt == tMetal: "INFINITY" else: "__int_as_float(0x7f800000)")
    if f == NegInf: return (if g.tgt == tMetal: "(-INFINITY)" else: "(-__int_as_float(0x7f800000))")
    # 9 significant digits round-trip a float32.
    return "(" & formatFloat(float64(f), ffScientific, 8) & "f)"
  discard g.cType(t, at)   # rejects float64 and host types
  if v.kind == ckFloat: g.fail("a float literal converted to `" & ty & "`", at)
  let digits = $v.i
  let suffix =
    if ty == "uint32": "u"
    elif ty == "int": "LL"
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
  case name
  of "+", "-", "*", "/", "<", "<=", "==":
    if args.len == 2: return "(" & args[0] & " " & name & " " & args[1] & ")"
    if args.len == 1 and name == "-": return "(-" & args[0] & ")"
    if args.len == 1 and name == "+": return args[0]
  of "div": return "(" & args[0] & " / " & args[1] & ")"
  of "mod": return "(" & args[0] & " % " & args[1] & ")"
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
      return "((" & g.cType(target, n) & ")(" & g.emitExpr(n[^1]) & "))"
    let tc = g.cType(target, n)
    let inner = g.emitExpr(n[^1])
    if tc == g.cType(source, n[^1]): inner
    else: "((" & tc & ")(" & inner & "))"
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
    g.emitExpr(base) & "[" & g.emitExpr(index[^1]) & "]"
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
        " && " & word & " >= 0) " & g.emitExpr(n[1]) & "[" & word & "] = 1u;\n"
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
  let prefix = if g.tgt == tMetal: "inline " else: "__device__ inline "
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
  of skUInt32: (if g.tgt == tMetal: "uint" else: "unsigned int")
  of skBool: "bool"

proc kernelText(g: var Gen, p: NimNode): (string, seq[KernelParam]) =
  ## One kernel's function; its helpers go to `g.defs`, its needs to `g.need*`.
  g.inKernel = true
  g.path = @[$p.name]
  let (params, index) = g.kernelParams(p)
  var body = ""
  g.emitStmt(p.body, "  ", body)
  let idx = g.cName(index)
  var sig: seq[string]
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
  (text, params)

proc preamble(g: Gen): string =
  ## The fixed device definitions the kernels need, each once.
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
  ## The consts `<name>Metal` and `<name>Cuda`: device definitions of the
  ## listed scalar procs (and of the procs they call), each named
  ## `kg_<proc name>`, for a hand-written kernel source to call. Like
  ## `deviceKernel`, it stops a*b + c fusing in this module's C;
  ## call it in the module that defines the procs. The source
  ## that includes them must set the CT-7 settings itself (Metal:
  ## `#pragma METAL fp contract(off)`; CUDA: the NVRTC flags).
  let metal = functionsSource(tMetal, fns)
  let cuda = functionsSource(tCuda, fns)
  result = newStmtList()
  # The listed procs run on the CPU too: CT-7 for this module.
  result.add quote do:
    when defined(gcc) or defined(clang):
      {.localPassC: "-ffp-contract=off".}
  result.add newConstStmt(postfix(ident($name & "Metal"), "*"), newLit(metal))
  result.add newConstStmt(postfix(ident($name & "Cuda"), "*"), newLit(cuda))

proc kernelsSource(tgt: Target, kernels: NimNode): string =
  var g = Gen(tgt: tgt)
  var texts = ""
  for k in kernels:
    if k.kind != nnkSym or k.getImpl.kind notin {nnkProcDef, nnkFuncDef}:
      error("deviceKernels: `" & k.repr & "` is not one kernel proc", k)
    let (text, _) = g.kernelText(k.getImpl)
    texts.add text & "\n"
  g.preamble & g.defs & texts

macro deviceKernels*(name: untyped, kernels: varargs[typed]): untyped =
  ## The consts `<name>Metal` and `<name>Cuda`: the listed `deviceKernel` procs as one
  ## source fragment, with the helpers and `kg_Layout`/`kg_at`/`kg_read` each defined once,
  ## and no `#include` or pragma, for a backend's kernel file to take in. The file must set
  ## the CT-7 settings itself.
  let metal = kernelsSource(tMetal, kernels)
  let cuda = kernelsSource(tCuda, kernels)
  result = newStmtList()
  result.add newConstStmt(postfix(ident($name & "Metal"), "*"), newLit(metal))
  result.add newConstStmt(postfix(ident($name & "Cuda"), "*"), newLit(cuda))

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
