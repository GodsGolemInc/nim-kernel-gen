// Test harness: loads a cubin built from a generated CUDA source, runs one
// kernel through the driver API and writes every buffer back.
//
//   cuda_run <kernel.cubin> <kernel> <threads> <kind>:<file> ...
//
// kind `b`: a buffer (copied to the device, passed as a pointer, copied back
// to "<file>.out"); kind `s`: a scalar passed by value (the file's bytes).
// Exit 0 on success, 1 with a message otherwise.
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int fail(const char *what, CUresult r) {
  const char *s = nullptr;
  cuGetErrorString(r, &s);
  fprintf(stderr, "cuda_run: %s: %s\n", what, s ? s : "?");
  return 1;
}

static bool readAll(const char *path, std::vector<unsigned char> &out) {
  FILE *f = fopen(path, "rb");
  if (!f) return false;
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  out.resize(n > 0 ? (size_t)n : 0);
  size_t got = n > 0 ? fread(out.data(), 1, (size_t)n, f) : 0;
  fclose(f);
  return got == out.size();
}

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: cuda_run <cubin> <kernel> <threads> <kind>:<file>...\n"); return 1; }
  CUresult r;
  if ((r = cuInit(0)) != CUDA_SUCCESS) return fail("cuInit", r);
  CUdevice dev;
  if ((r = cuDeviceGet(&dev, 0)) != CUDA_SUCCESS) return fail("cuDeviceGet", r);
  CUcontext ctx;
  if ((r = cuDevicePrimaryCtxRetain(&ctx, dev)) != CUDA_SUCCESS) return fail("retain", r);
  if ((r = cuCtxSetCurrent(ctx)) != CUDA_SUCCESS) return fail("setCurrent", r);
  CUmodule mod;
  if ((r = cuModuleLoad(&mod, argv[1])) != CUDA_SUCCESS) return fail("cuModuleLoad", r);
  CUfunction fn;
  if ((r = cuModuleGetFunction(&fn, mod, argv[2])) != CUDA_SUCCESS) return fail("kernel", r);
  unsigned int threads = (unsigned int)strtoul(argv[3], nullptr, 10);
  int nargs = argc - 4;
  std::vector<std::vector<unsigned char>> host(nargs);
  std::vector<CUdeviceptr> dptr(nargs, 0);
  std::vector<bool> isBuf(nargs, false);
  std::vector<void *> params(nargs);
  for (int k = 0; k < nargs; k++) {
    const char *spec = argv[4 + k];
    if (strlen(spec) < 3 || spec[1] != ':') { fprintf(stderr, "cuda_run: bad arg %s\n", spec); return 1; }
    if (!readAll(spec + 2, host[k])) { fprintf(stderr, "cuda_run: cannot read %s\n", spec + 2); return 1; }
    if (spec[0] == 'b') {
      isBuf[k] = true;
      size_t n = host[k].size() > 0 ? host[k].size() : 4;
      if ((r = cuMemAlloc(&dptr[k], n)) != CUDA_SUCCESS) return fail("cuMemAlloc", r);
      if (host[k].size() > 0 && (r = cuMemcpyHtoD(dptr[k], host[k].data(), host[k].size())) != CUDA_SUCCESS)
        return fail("HtoD", r);
      params[k] = &dptr[k];
    } else {
      params[k] = host[k].data();
    }
  }
  unsigned int block = 256;
  unsigned int grid = (threads + block - 1) / block;
  if (grid == 0) grid = 1;
  if ((r = cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, nullptr, params.data(), nullptr)) != CUDA_SUCCESS)
    return fail("launch", r);
  if ((r = cuCtxSynchronize()) != CUDA_SUCCESS) return fail("synchronize", r);
  for (int k = 0; k < nargs; k++) {
    if (!isBuf[k]) continue;
    if (host[k].size() > 0 && (r = cuMemcpyDtoH(host[k].data(), dptr[k], host[k].size())) != CUDA_SUCCESS)
      return fail("DtoH", r);
    std::string out = std::string(argv[4 + k] + 2) + ".out";
    FILE *f = fopen(out.c_str(), "wb");
    if (!f) { fprintf(stderr, "cuda_run: cannot write %s\n", out.c_str()); return 1; }
    fwrite(host[k].data(), 1, host[k].size(), f);
    fclose(f);
    cuMemFree(dptr[k]);
  }
  cuModuleUnload(mod);
  cuDevicePrimaryCtxRelease(dev);
  return 0;
}
