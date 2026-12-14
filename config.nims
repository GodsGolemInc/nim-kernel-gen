# 開発の作業 (`nim <task>`)。make を使わない。一覧は `nim help` の末尾。
#
#   nim test       tests/external/test_*.nim を名前の順に (CPU。macOS では Metal の核も走る)
#   nim testCuda   同じ試験を -d:kernelGenCuda で (nvcc と NVIDIA の GPU がある機械で)
#
# nimble の task にしないのは、build・test・install が nimble の組み込みのコマンドと重なり、
# 依存の解決も走るため (nim-compute の config.nims と同じ)。

import std/[os, strutils, algorithm]

proc runExternal(defines: string) =
  mkDir("bin/tests")
  var files: seq[string]
  for f in listFiles("tests/external"):
    let name = f.extractFilename
    if name.startsWith("test_") and name.endsWith(".nim"): files.add f
  files.sort()
  for t in files:
    echo "== " & t & " " & defines
    exec "nim c -r --hints:off " & defines & " -o:bin/tests/" &
      t.extractFilename.changeFileExt("") & " " & t

task test, "tests/external/test_*.nim in name order":
  runExternal("")

task testCuda, "the same tests with the CUDA checks (on a machine with nvcc and an NVIDIA GPU)":
  runExternal("-d:kernelGenCuda")
