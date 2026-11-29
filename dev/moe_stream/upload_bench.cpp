// How fast do host-to-card copies of expert-sized pieces go, by pattern? (2026-11-29, step 19 in README.md)
//
// The streamed model sends every expert to each card as three pieces of 3.34 MB, each one launched
// (cudaMemcpy2DAsync, one row) and waited for (cudaStreamSynchronize) before the next. This program copies pinned
// host memory to one or both cards in pieces, in a chosen pattern, and prints the rate each card received at.
//
//   upload_bench --mem malloc|huge --devs 0|1|01 --total-gb 4 --cfg threads,piece_bytes,queue,call [--cfg ...]
//     mem     malloc: cudaMallocHost (what the loader's RAM cache is); huge: anonymous memory on 2 MiB pages,
//             registered with cudaHostRegister
//     threads copying threads a card, each on its own stream (cudaStreamPerThread), as the loader's are
//     queue   copies launched between waits: 1 = wait after every copy (today), 3 = once an expert,
//             0 = once at the very end
//     call    1d: cudaMemcpyAsync; 2d: cudaMemcpy2DAsync with one row (today)
// One JSON line a configuration. Built by upload_bench.py.

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

struct cfg {
    int    threads = 1;
    size_t piece   = 3342336;
    int    queue   = 1;
    bool   two_d   = true;
};

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static long anon_huge_kb() {
    FILE * f = fopen("/proc/self/smaps_rollup", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "AnonHugePages: %ld kB", &kb) == 1) break;
    }
    fclose(f);
    return kb;
}

int main(int argc, char ** argv) {
    std::string mem = "malloc", devs = "01";
    double total_gb = 4.0;
    size_t host_bytes = (size_t) 4 << 30;
    std::vector<cfg> cfgs;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--mem" && i + 1 < argc) mem = argv[++i];
        else if (a == "--devs" && i + 1 < argc) devs = argv[++i];
        else if (a == "--total-gb" && i + 1 < argc) total_gb = atof(argv[++i]);
        else if (a == "--host-gb" && i + 1 < argc) host_bytes = (size_t) (atof(argv[++i]) * (1 << 30));
        else if (a == "--cfg" && i + 1 < argc) {
            cfg c;
            char call[8] = "2d";
            long piece = 0;
            if (sscanf(argv[++i], "%d,%ld,%d,%7s", &c.threads, &piece, &c.queue, call) != 4) { fprintf(stderr, "bad --cfg\n"); return 1; }
            c.piece = (size_t) piece;
            c.two_d = std::string(call) == "2d";
            cfgs.push_back(c);
        } else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    std::vector<int> dev_ids;
    for (char ch : devs) dev_ids.push_back(ch - '0');

    // host memory, pinned for every card
    uint8_t * host = nullptr;
    long huge_kb = 0;
    CHECK(cudaSetDevice(dev_ids[0]));
    if (mem == "huge") {
        const size_t two_mb = (size_t) 2 << 20;
        uint8_t * raw = (uint8_t *) mmap(nullptr, host_bytes + two_mb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) { perror("mmap"); return 1; }
        host = (uint8_t *) (((uintptr_t) raw + two_mb - 1) & ~(uintptr_t) (two_mb - 1));
        madvise(host, host_bytes, MADV_HUGEPAGE);
        memset(host, 0x5a, host_bytes);
        huge_kb = anon_huge_kb();
        CHECK(cudaHostRegister(host, host_bytes, cudaHostRegisterPortable));
    } else {
        CHECK(cudaMallocHost((void **) &host, host_bytes));
        memset(host, 0x5a, host_bytes);
    }

    // a destination on every card
    const size_t dev_bytes = (size_t) 1 << 30;
    std::vector<void *> dst(dev_ids.size(), nullptr);
    for (size_t d = 0; d < dev_ids.size(); d++) {
        CHECK(cudaSetDevice(dev_ids[d]));
        CHECK(cudaMalloc(&dst[d], dev_bytes));
    }

    for (const cfg & c : cfgs) {
        const size_t n_dev = dev_ids.size();
        // every card's threads walk their own part of the host memory, piece after piece
        const size_t per_dev_host = host_bytes / n_dev;
        const size_t n_pieces_total = (size_t) (total_gb * 1e9 / c.piece);
        const size_t per_thread = std::max<size_t>(1, n_pieces_total / c.threads);
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<double> t_end(n_dev * c.threads, 0.0);
        std::vector<std::thread> th;
        for (size_t d = 0; d < n_dev; d++) {
            for (int t = 0; t < c.threads; t++) {
                th.emplace_back([&, d, t]() {
                    CHECK(cudaSetDevice(dev_ids[d]));
                    const size_t span_h = per_dev_host / c.threads;
                    const size_t span_d = dev_bytes / c.threads;
                    const uint8_t * h0 = host + d*per_dev_host + (size_t) t*span_h;
                    uint8_t * d0 = (uint8_t *) dst[d] + (size_t) t*span_d;
                    // a first copy outside the clock: the thread's stream and the card's context come up here
                    CHECK(cudaMemcpyAsync(d0, h0, std::min(c.piece, span_d), cudaMemcpyHostToDevice, cudaStreamPerThread));
                    CHECK(cudaStreamSynchronize(cudaStreamPerThread));
                    ready++;
                    while (!go.load(std::memory_order_acquire)) { }
                    size_t oh = 0, od = 0;
                    for (size_t i = 0; i < per_thread; i++) {
                        if (oh + c.piece > span_h) oh = 0;
                        if (od + c.piece > span_d) od = 0;
                        if (c.two_d) {
                            CHECK(cudaMemcpy2DAsync(d0 + od, c.piece, h0 + oh, c.piece, c.piece, 1, cudaMemcpyHostToDevice, cudaStreamPerThread));
                        } else {
                            CHECK(cudaMemcpyAsync(d0 + od, h0 + oh, c.piece, cudaMemcpyHostToDevice, cudaStreamPerThread));
                        }
                        oh += c.piece;
                        od += c.piece;
                        if (c.queue > 0 && (i + 1) % (size_t) c.queue == 0) {
                            CHECK(cudaStreamSynchronize(cudaStreamPerThread));
                        }
                    }
                    CHECK(cudaStreamSynchronize(cudaStreamPerThread));
                    t_end[d*c.threads + t] = now();
                });
            }
        }
        while (ready.load() < (int) (n_dev * c.threads)) { std::this_thread::yield(); }
        const double t0 = now();
        go.store(true, std::memory_order_release);
        for (auto & x : th) x.join();
        printf("{\"mem\": \"%s\", \"huge_kb\": %ld, \"devs\": \"%s\", \"threads\": %d, \"piece\": %zu, \"queue\": %d, \"call\": \"%s\", \"gb_s\": [",
                mem.c_str(), huge_kb, devs.c_str(), c.threads, c.piece, c.queue, c.two_d ? "2d" : "1d");
        for (size_t d = 0; d < n_dev; d++) {
            double last = 0;
            for (int t = 0; t < c.threads; t++) last = std::max(last, t_end[d*c.threads + t]);
            printf("%s%.3f", d ? ", " : "", per_thread * c.threads * c.piece / 1e9 / (last - t0));
        }
        printf("]}\n");
        fflush(stdout);
    }
    return 0;
}
