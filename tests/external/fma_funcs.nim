## A module whose only generator call is deviceFunctions (KERNELGEN-17): its procs
## are CPU procs too and must not fuse a*b + c (CT-7).

import kernel_gen

func mulAddF*(a, b, c: float32): float32 = a * b + c

deviceFunctions(fmaLib, mulAddF)
