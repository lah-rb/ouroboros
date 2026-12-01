// dev/moe_stream/spin_test2.cu (step 44): which CUDA calls on another thread hang while a kernel spins waiting for the host.
// nvcc -O2 -arch=sm_86 -o spin_test2 spin_test2.cu; ./spin_test2 M W for M in 0..2, W in 0..3 (see below). 2026-12-01: only
// M=1 with W=2 or W=3 hang: an allocation on another thread while the main thread waits in a copy into pageable memory.
// While a kernel spins on stream s (polling pinned memory), the main thread does M and another thread does W;
// the other thread then releases the kernel. Hangs show which pairs the driver serializes.
// M: 0 = cudaStreamSynchronize(s); 1 = cudaMemcpyAsync D2H into pageable memory on s; 2 = D2H into pinned memory on s + sync
// W: 0 = H2D from pageable on cudaStreamPerThread + sync; 1 = H2D from pinned; 2 = cudaMallocHost(64 MiB); 3 = cudaMalloc(64 MiB)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
__global__ void spin(volatile int * flag) { while (*flag == 0) { __nanosleep(256); } }
int main(int argc, char ** argv) {
    const int M = atoi(argv[1]), W = atoi(argv[2]);
    CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
    CK(cudaSetDevice(0));
    int * flag; CK(cudaHostAlloc((void **) &flag, 64, cudaHostAllocMapped | cudaHostAllocPortable)); *flag = 0;
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const size_t n = 64u << 20;
    void * d; CK(cudaMalloc(&d, n));
    void * d2; CK(cudaMalloc(&d2, 4096));
    void * hpage = malloc(n); void * hpin; CK(cudaMallocHost(&hpin, n));
    void * mpage = malloc(4096); void * mpin; CK(cudaMallocHost(&mpin, 4096));
    spin<<<1, 1, 0, s>>>(flag);
    CK(cudaGetLastError());
    std::thread t([&] {
        CK(cudaSetDevice(0));
        std::this_thread::sleep_for(std::chrono::milliseconds(200)); // the main thread is in its call by now
        auto t0 = std::chrono::steady_clock::now();
        void * p = nullptr;
        if (W == 0) { CK(cudaMemcpyAsync(d, hpage, n, cudaMemcpyHostToDevice, cudaStreamPerThread)); CK(cudaStreamSynchronize(cudaStreamPerThread)); }
        if (W == 1) { CK(cudaMemcpyAsync(d, hpin, n, cudaMemcpyHostToDevice, cudaStreamPerThread)); CK(cudaStreamSynchronize(cudaStreamPerThread)); }
        if (W == 2) { CK(cudaMallocHost(&p, n)); }
        if (W == 3) { CK(cudaMalloc(&p, n)); }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("M=%d W=%d: the other thread's call returned in %.2f ms\n", M, W, ms);
        fflush(stdout);
        *(volatile int *) flag = 1;
    });
    if (M == 0) { CK(cudaStreamSynchronize(s)); }
    if (M == 1) { CK(cudaMemcpyAsync(mpage, d2, 4096, cudaMemcpyDeviceToHost, s)); CK(cudaStreamSynchronize(s)); }
    if (M == 2) { CK(cudaMemcpyAsync(mpin, d2, 4096, cudaMemcpyDeviceToHost, s)); CK(cudaStreamSynchronize(s)); }
    t.join();
    return 0;
}
