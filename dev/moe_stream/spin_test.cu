// dev/moe_stream/spin_test.cu (step 44): the deadlock behind LLAMA_MOE_STREAM_GPU_ROUTE needing CUDA_MODULE_LOADING=EAGER.
// nvcc -O2 -arch=sm_86 -o spin_test spin_test.cu; ./spin_test hangs under the default lazy loading, passes with
// CUDA_MODULE_LOADING=EAGER ./spin_test
// The main thread launches a kernel for the first time (another stream) while a spinning kernel runs; another
// thread then copies host to device and releases the spinner. Under lazy module loading the first launch may need a
// context synchronization, which waits for the spinner.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
__global__ void spin(volatile int * flag) { while (*flag == 0) { __nanosleep(256); } }
__global__ void other(float * x) { x[threadIdx.x] += 1.0f; }
int main() {
    CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
    CK(cudaSetDevice(0));
    int * flag; CK(cudaHostAlloc((void **) &flag, 64, cudaHostAllocMapped | cudaHostAllocPortable)); *flag = 0;
    cudaStream_t s, s2; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    const size_t n = 64u << 20;
    void * d; CK(cudaMalloc(&d, n)); float * x; CK(cudaMalloc(&x, 4096));
    void * h; CK(cudaMallocHost(&h, n));
    spin<<<1, 1, 0, s>>>(flag);
    CK(cudaGetLastError());
    std::thread t([&] {
        CK(cudaSetDevice(0));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        auto t0 = std::chrono::steady_clock::now();
        CK(cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, cudaStreamPerThread));
        CK(cudaStreamSynchronize(cudaStreamPerThread));
        printf("the other thread's copy returned in %.2f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        fflush(stdout);
        *(volatile int *) flag = 1;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    auto t0 = std::chrono::steady_clock::now();
    other<<<1, 32, 0, s2>>>(x); // first launch of this kernel
    printf("first launch of another kernel returned in %.2f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    fflush(stdout);
    CK(cudaStreamSynchronize(s));
    t.join();
    printf("ok\n");
    return 0;
}
