// Test harness: compiles a Metal source the way the Metal backend does
// (MTLMathModeSafe), runs one kernel and writes every buffer back.
//
//   metal_run <src.metal> <kernel> <threads> <buf0> [<buf1> ...]
//
// Buffer k is the contents of file k bound at [[buffer(k)]]; after the run
// it is written to "<file>.out". Exit 0 on success, 1 with a message otherwise.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static int fail(NSString *msg) {
  fprintf(stderr, "metal_run: %s\n", msg.UTF8String);
  return 1;
}

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc < 5) return fail(@"usage: metal_run <src> <kernel> <threads> <buf>...");
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:@(argv[1])
                                              encoding:NSUTF8StringEncoding error:&err];
    if (!src) return fail(err.localizedDescription);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return fail(@"no Metal device");
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) return fail(err.localizedDescription);
    id<MTLFunction> fn = [lib newFunctionWithName:@(argv[2])];
    if (!fn) return fail(@"kernel not found");
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) return fail(err.localizedDescription);
    NSUInteger threads = (NSUInteger)strtoull(argv[3], NULL, 10);
    NSMutableArray<id<MTLBuffer>> *bufs = [NSMutableArray array];
    for (int k = 4; k < argc; k++) {
      NSData *d = [NSData dataWithContentsOfFile:@(argv[k])];
      if (!d) return fail([NSString stringWithFormat:@"cannot read %s", argv[k]]);
      id<MTLBuffer> b = [dev newBufferWithBytes:d.bytes length:MAX(d.length, (NSUInteger)4)
                                        options:MTLResourceStorageModeShared];
      [bufs addObject:b];
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    for (NSUInteger k = 0; k < bufs.count; k++) [enc setBuffer:bufs[k] offset:0 atIndex:k];
    NSUInteger tg = MIN(pso.maxTotalThreadsPerThreadgroup, MAX(threads, (NSUInteger)1));
    [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) return fail(cb.error.localizedDescription);
    for (int k = 4; k < argc; k++) {
      NSData *orig = [NSData dataWithContentsOfFile:@(argv[k])];
      NSData *out = [NSData dataWithBytes:bufs[k - 4].contents length:orig.length];
      NSString *path = [NSString stringWithFormat:@"%s.out", argv[k]];
      if (![out writeToFile:path atomically:YES]) return fail(@"cannot write output");
    }
  }
  return 0;
}
