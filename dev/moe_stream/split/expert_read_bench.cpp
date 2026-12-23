// How long one expert takes to come off a member's drive (rig + Mac split, rung 1e): what a member whose set of experts
// moves while it serves would wait for.
//
//   expert_read_bench OFFSETS SECONDS
//
// OFFSETS (rung1e.py offsets writes it) holds one expert a line: "<file> <offset> <bytes>" for each of its tensors. Experts are
// read in a random order, no expert twice in a run, uncached (F_NOCACHE): Q at a time, whole, and one at a time in pieces of
// 1 MiB over 16 threads, which is the least time one expert can take.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

struct piece { int fd; int64_t at, n; };
using clk = std::chrono::steady_clock;

static double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

static void read_all(const piece & p, char * buf, size_t cap) {
    const int64_t page = 16384, from = p.at/page*page, to = (p.at + p.n + page - 1)/page*page;
    for (int64_t at = from; at < to; ) {
        const ssize_t got = pread(p.fd, buf, (size_t) std::min<int64_t>((int64_t) cap, to - at), at);
        if (got <= 0) {
            if (at >= p.at + p.n) { return; } // the file's end is inside the last page
            perror("pread"); _Exit(1);
        }
        at += got;
    }
}

static void report(const char * what, std::vector<double> & t, double seconds, double bytes) {
    std::sort(t.begin(), t.end());
    auto q = [&](double p) { return t[std::min(t.size() - 1, (size_t) (p*t.size()))]; };
    printf("%-34s %6zu experts, %7.1f a second, %5.2f GB/s, ms an expert p50 %6.2f p90 %6.2f p99 %6.2f\n",
            what, t.size(), t.size()/seconds, bytes/seconds/1e9, q(0.5), q(0.9), q(0.99));
    fflush(stdout);
}

int main(int argc, char ** argv) {
    if (argc != 3) { fprintf(stderr, "usage: expert_read_bench OFFSETS SECONDS\n"); return 2; }
    const double limit = atof(argv[2]);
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
                fcntl(fd, F_RDAHEAD, 0);
                fds[file] = fd;
            }
            e.push_back({ fds[file], at, n });
        }
        experts.push_back(e);
    }
    std::mt19937 rng(20261222);
    std::shuffle(experts.begin(), experts.end(), rng);
    std::atomic<size_t> next{0};
    double one = 0;
    for (auto & p : experts[0]) { one += p.n; }
    printf("%zu experts of %.2f MB\n", experts.size(), one/1e6);

    for (int q : { 1, 4, 16 }) {
        std::vector<std::vector<double>> took(q);
        std::vector<std::thread> pool;
        const auto t0 = clk::now();
        for (int w = 0; w < q; w++) {
            pool.emplace_back([&, w] {
                char * buf = (char *) aligned_alloc(16384, 16 << 20);
                while (ms(t0, clk::now()) < 1000*limit) {
                    const size_t i = next++;
                    if (i >= experts.size()) { break; }
                    const auto a = clk::now();
                    for (auto & p : experts[i]) { read_all(p, buf, 16 << 20); }
                    took[w].push_back(ms(a, clk::now()));
                }
                free(buf);
            });
        }
        for (auto & t : pool) { t.join(); }
        const double s = ms(t0, clk::now())/1000;
        std::vector<double> all;
        for (auto & t : took) { all.insert(all.end(), t.begin(), t.end()); }
        report(("whole, " + std::to_string(q) + " at a time").c_str(), all, s, one*all.size());
    }
    { // one expert at a time, its bytes over 16 threads
        const int q = 16;
        std::vector<double> all;
        std::vector<piece> work;
        std::atomic<size_t> at{0}, done{0}, round{0};
        std::atomic<bool> stop{false};
        std::vector<std::thread> pool;
        for (int w = 0; w < q; w++) {
            pool.emplace_back([&] {
                char * buf = (char *) aligned_alloc(16384, 2 << 20);
                for (size_t seen = 0; ; seen++) {
                    while (round.load() == seen) { if (stop) { free(buf); return; } }
                    for (size_t i; (i = at++) < work.size(); ) { read_all(work[i], buf, 2 << 20); }
                    done++;
                }
            });
        }
        const auto t0 = clk::now();
        while (ms(t0, clk::now()) < 1000*limit) {
            const size_t i = next++;
            if (i >= experts.size()) { break; }
            work.clear();
            for (auto & p : experts[i]) {
                for (int64_t o = 0; o < p.n; o += 1 << 20) { work.push_back({ p.fd, p.at + o, std::min<int64_t>(1 << 20, p.n - o) }); }
            }
            at = 0; done = 0;
            const auto a = clk::now();
            round++;
            while (done.load() < (size_t) q) { }
            all.push_back(ms(a, clk::now()));
        }
        const double s = ms(t0, clk::now())/1000;
        stop = true;
        for (auto & t : pool) { t.join(); }
        report("one at a time, 1 MiB x 16 threads", all, s, one*all.size());
    }
    return 0;
}
