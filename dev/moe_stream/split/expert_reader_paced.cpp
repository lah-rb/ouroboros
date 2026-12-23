// Reads experts off a member's drive at a given pace while the member serves (rig + Mac split; drive_beside.py): what a set of
// experts that moves would put on the machine.
//
//   expert_reader_paced OFFSETS RATE PIDFILE      (OFFSETS: rung1e.py offsets)
//
// RATE experts a second in even steps, over 2 threads of the utility class, uncached, each copied into a buffer of its own as a swap
// would be. Runs until SIGTERM, then prints how long an expert took from the moment it was due, and how many a second it kept up.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <mutex>
#include <pthread/qos.h>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

struct piece { int fd; int64_t at, n; };
using clk = std::chrono::steady_clock;
static std::atomic<bool> g_stop{false};

int main(int argc, char ** argv) {
    if (argc != 4) { fprintf(stderr, "usage: expert_reader_paced OFFSETS RATE PIDFILE\n"); return 2; }
    const double rate = atof(argv[2]);
    std::map<std::string, int> fds;
    std::vector<std::vector<piece>> experts;
    std::ifstream f(argv[1]);
    for (std::string line; std::getline(f, line); ) {
        std::istringstream in(line);
        std::vector<piece> e;
        std::string file;
        int64_t at, n;
        while (in >> file >> at >> n) {
            if (!fds.count(file)) {
                const int fd = open(file.c_str(), O_RDONLY);
                if (fd < 0) { perror(file.c_str()); return 1; }
                fcntl(fd, F_NOCACHE, 1);
                fds[file] = fd;
            }
            e.push_back({ fds[file], at, n });
        }
        experts.push_back(e);
    }
    std::mt19937 rng(20261223);
    std::shuffle(experts.begin(), experts.end(), rng);
    signal(SIGTERM, [](int) { g_stop = true; });
    std::ofstream(argv[3]) << getpid() << "\n";

    std::atomic<size_t> next{0};
    std::mutex mtx;
    std::vector<double> late, took;
    const auto t0 = clk::now();
    std::vector<std::thread> pool;
    for (int w = 0; w < 2; w++) {
        pool.emplace_back([&] {
            pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
            const int64_t page = 16384;
            std::vector<char> into(32 << 20);
            char * staging = (char *) aligned_alloc(page, 16 << 20);
            while (!g_stop) {
                const size_t i = next++;
                const auto due = t0 + std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(i/rate));
                while (!g_stop && clk::now() < due) { std::this_thread::sleep_for(std::min<clk::duration>(due - clk::now(), std::chrono::milliseconds(50))); }
                if (g_stop) { break; }
                const auto a = clk::now();
                size_t dst = 0;
                for (const auto & p : experts[i % experts.size()]) {
                    const int64_t from = p.at/page*page, to = (p.at + p.n + page - 1)/page*page;
                    for (int64_t at = from; at < to; ) {
                        const ssize_t got = pread(p.fd, staging, (size_t) std::min<int64_t>(16 << 20, to - at), at);
                        if (got <= 0) { break; }
                        const size_t n = std::min((size_t) got, into.size() - dst);
                        memcpy(into.data() + dst, staging, n);
                        dst += n;
                        at += got;
                    }
                }
                const auto b = clk::now();
                std::lock_guard<std::mutex> lock(mtx);
                late.push_back(std::chrono::duration<double, std::milli>(b - due).count());
                took.push_back(std::chrono::duration<double, std::milli>(b - a).count());
            }
            free(staging);
        });
    }
    for (auto & t : pool) { t.join(); }
    const double s = std::chrono::duration<double>(clk::now() - t0).count();
    std::sort(late.begin(), late.end());
    std::sort(took.begin(), took.end());
    auto q = [](const std::vector<double> & v, double p) { return v.empty() ? 0.0 : v[std::min(v.size() - 1, (size_t) (p*v.size()))]; };
    printf("{\"asked a second\": %.0f, \"read a second\": %.1f, \"experts\": %zu, \"ms a read p50\": %.2f, \"p99\": %.2f, \"ms from due p50\": %.2f, \"from due p99\": %.2f}\n",
            rate, took.size()/s, took.size(), q(took, 0.5), q(took, 0.99), q(late, 0.5), q(late, 0.99));
    unlink(argv[3]);
    return 0;
}
