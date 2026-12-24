# Package

version       = "0.1.0"
author        = "Gods & Golem, Inc"
description   = "One typed Nim proc becomes the CPU proc it already is plus the Metal, CUDA and GLSL (Vulkan) source of the same body as a device kernel."
license       = "Apache-2.0"
srcDir        = "src"

# Dependencies
requires "nim >= 2.2.8"

task test, "Run the test suite":
  exec "nim test"
