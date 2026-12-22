// Rung A1 of the rig + Mac split plan (2026-12-22): bytes a second delivered to this machine from the
// three-NVMe stripe, read the way the streaming loader reads it, from a network byte source (the Mac's
// a1_sender), or from both, with the network source standing in for a fourth stripe member. CPU and
// disk only: no GPU, no model. Every file is opened O_RDONLY | O_DIRECT.
//
// The loader's pattern (llama-moe-stream.cpp, load_packed + reader_loop; MiMo's production config):
// a load is one expert's packed record (6 pieces, ~18 MB in pack format 3). Each piece is cut into
// read_chunk preads (128 KiB; prompt waves 1 MiB), block-aligned, put on one queue that a pool of 32
// reader threads serves; the load is done when its last chunk is. Up to 12 loads are in flight
// (8 I/O workers + 4 read-ahead threads). Here a worker thread plays one in-flight load at a time.
//
// Two pools of workers:
//   A  --loads N --share F   every load takes the fraction F of its chunks from the network (spread
//                            through the load as a fourth RAID0 member's chunks would be) and the rest
//                            from the files: F = 0 the stripe alone, F = 1 the network alone,
//                            F = 0.25 an equal fourth member, F = B / (S + B) a weighted one.
//   B  --net-loads M         network-only loads that run beside pool A, uncoupled (the sum test).
// Network chunks go to --conns TCP connections, each keeping up to --depth requests in flight.
// The connections either are dialed from here (--host H --port P) or, as on the Mac, are dialed by
// the sender to this reader's listener (--listen ADDR:PORT): the reader takes --conns of them, then
// closes its listener. --bind-dev holds every socket to the link's interface (SO_BINDTODEVICE).
// The sender's own counters (bytes served, its CPU time) are asked for on the first connection
// at the window's start and after the run.
//
// --files reads plain files instead (the chipset drives' own filesystems); --interleave-kib lays each
// record over the files in turn, a unit each, as a RAID0 of them would (a record wholly in one file
// keeps the readers on one drive at a time: they serve the queue's head, one record's chunks).
//
//   a1_read (--pack-dir D | --files a:b:c [--record-kib K] [--interleave-kib U]) [--chunk-kib 128] [--readers 32]
//           [--loads 12] [--share 0] [--net-loads 0] [(--host H --port P | --listen A:P) --conns 4
//           --depth 8 --bind-dev IF] [--warmup 2] [--seconds 20] --label L --out F.json
//
// The JSON holds the window's bytes by source, a 0.5 s series, latency percentiles (per chunk: the
// read itself and enqueue-to-done; per load), CPU (this process, its threads by kind, the machine
// from /proc/stat) and raw snapshots of /proc/diskstats and the interfaces' counters at the
// window's two ends. rung_a1.py turns them into rates.
//
//   gcc -O2 -Wall -pthread -o a1_read a1_read.c
#define _GNU_SOURCE
#include "a1_proto.h"

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define ALIGN     4096u
#define MAX_DEPTH 64
#define MAX_CONNS 32
#define MAX_TASKS_PER_PIECE_SLACK 2

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static uint64_t rng_next(uint64_t * s) {  // xorshift64*
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static double rng_unit(uint64_t * s) {
    return (double) (rng_next(s) >> 11) / 9007199254740992.0;
}

// ------------------------------------------------------------------ options

static struct {
    const char * pack_dir;
    const char * files;
    uint64_t     record_bytes;
    uint64_t     interleave;  // plain files: a record laid over the files in units of this, as RAID0 would
    uint32_t     chunk;
    int          readers;
    int          loads;
    double       share;
    int          net_loads;
    const char * host;
    int          port;
    const char * listen_at;
    const char * bind_dev;
    int          conns;
    int          depth;
    double       reply_timeout;  // seconds: a link that dies without a FIN fails the arm, not hangs it
    double       warmup;
    double       seconds;
    const char * label;
    const char * out;
    uint64_t     seed;
} O = {
    .record_bytes = 17724ull * 1024, .chunk = 128u * 1024, .readers = 32, .loads = 12, .share = 0.0,
    .conns = 4, .depth = 8, .reply_timeout = 15.0, .warmup = 2.0, .seconds = 20.0, .seed = 12345,
};

// ------------------------------------------------------------------ errors

static pthread_mutex_t g_err_mtx = PTHREAD_MUTEX_INITIALIZER;
static char            g_err[1024];
static atomic_int      g_failed;

static void fail_once(const char * fmt, ...) {
    pthread_mutex_lock(&g_err_mtx);
    if (g_err[0] == '\0') {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(g_err, sizeof(g_err), fmt, ap);
        va_end(ap);
    }
    pthread_mutex_unlock(&g_err_mtx);
    atomic_store(&g_failed, 1);
}

// ------------------------------------------------------------------ samples

typedef struct {
    uint64_t * v;
    size_t     n, cap;
} samples_t;

static void samples_add(samples_t * s, int64_t ns) {
    if (s->n == s->cap) {
        s->cap = s->cap ? s->cap * 2 : 65536;
        s->v   = realloc(s->v, s->cap * sizeof(uint64_t));
        if (s->v == NULL) {
            fprintf(stderr, "out of memory for samples\n");
            _exit(4);
        }
    }
    s->v[s->n++] = ns > 0 ? (uint64_t) ns : 0;
}

static int cmp_u64(const void * a, const void * b) {
    uint64_t x = *(const uint64_t *) a, y = *(const uint64_t *) b;
    return x < y ? -1 : x > y;
}

// ------------------------------------------------------------------ the window

static _Atomic int64_t g_ws = INT64_MAX;  // window start / end (ns); a sample counts if it completes inside
static _Atomic int64_t g_we = INT64_MAX;
static atomic_ullong   g_bytes_file, g_bytes_net, g_chunks_file, g_chunks_net;
static atomic_ullong   g_loads_a, g_loads_b, g_mismatch;
static atomic_int      g_stop_issue;

static bool in_window(int64_t t) {
    return t >= atomic_load(&g_ws) && t < atomic_load(&g_we);
}

// ------------------------------------------------------------------ sources

struct pack_piece {
    uint64_t off;
    uint32_t size, zero;
};

typedef struct {
    int                 fd;
    uint32_t            n_expert, nk;
    struct pack_piece * index;
} packfile_t;

typedef struct {
    int      fd;
    uint64_t size;
    char     path[512];
} plainfile_t;

static packfile_t * g_packs;
static int          g_n_packs;
static plainfile_t  g_plains[64];
static int          g_n_plains;
static uint64_t     g_max_span;  // the largest record's span in bytes (buffer size a load needs)
static size_t       g_max_tasks;  // the most chunk tasks one load makes
static double       g_mean_record;  // packed bytes a record, averaged over the index

static void * aligned(size_t n) {
    void * p = NULL;
    if (posix_memalign(&p, ALIGN, (n + ALIGN - 1) / ALIGN * ALIGN) != 0) {
        return NULL;
    }
    return p;
}

static void open_packs(const char * dir) {
    DIR * d = opendir(dir);
    if (d == NULL) {
        fprintf(stderr, "cannot open %s: %s\n", dir, strerror(errno));
        exit(2);
    }
    uint8_t *       head = aligned(65536);
    struct dirent * e;
    int             cap  = 0;
    double          sum  = 0;
    uint64_t        nrec = 0;
    while ((e = readdir(d)) != NULL) {
        int layer = -1;
        char tail[8] = { 0 };
        if (sscanf(e->d_name, "blk.%d.pa%2s", &layer, tail) != 2 || strcmp(tail, "ck") != 0) {
            continue;
        }
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
        int fd = open(path, O_RDONLY | O_DIRECT);
        if (fd < 0) {
            fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
            exit(2);
        }
        if (pread(fd, head, 65536, 0) != 65536 || memcmp(head, "MOEPACK", 7) != 0) {
            fprintf(stderr, "%s: not a pack file\n", path);
            exit(2);
        }
        uint32_t h[7];
        memcpy(h, head + 8, sizeof(h));
        const uint32_t n_expert = h[1], nk = h[2] * h[3];
        if (nk == 0 || nk > 8 || 8192 + (size_t) n_expert * nk * sizeof(struct pack_piece) > 65536) {
            fprintf(stderr, "%s: unexpected header (experts %u, pieces %u)\n", path, n_expert, nk);
            exit(2);
        }
        if (g_n_packs == cap) {
            cap     = cap ? cap * 2 : 128;
            g_packs = realloc(g_packs, cap * sizeof(packfile_t));
        }
        packfile_t * pk = &g_packs[g_n_packs++];
        pk->fd          = fd;
        pk->n_expert    = n_expert;
        pk->nk          = nk;
        pk->index       = malloc((size_t) n_expert * nk * sizeof(struct pack_piece));
        memcpy(pk->index, head + 8192, (size_t) n_expert * nk * sizeof(struct pack_piece));
        for (uint32_t x = 0; x < n_expert; x++) {
            const struct pack_piece * px   = &pk->index[(size_t) x * nk];
            uint64_t                  span = 0, bytes = 0;
            size_t                    nt   = 0;
            for (uint32_t k = 0; k < nk; k++) {
                const uint64_t s = ((uint64_t) px[k].size + ALIGN - 1) / ALIGN * ALIGN;
                const uint64_t end = px[k].off - px[0].off + s;
                span = end > span ? end : span;
                nt += (s + O.chunk - 1) / O.chunk;
                bytes += px[k].size;
            }
            g_max_span  = span > g_max_span ? span : g_max_span;
            g_max_tasks = nt > g_max_tasks ? nt : g_max_tasks;
            sum += (double) bytes;
            nrec++;
        }
    }
    closedir(d);
    free(head);
    if (g_n_packs == 0) {
        fprintf(stderr, "no blk.*.pack files in %s\n", dir);
        exit(2);
    }
    g_mean_record = sum / (double) nrec;
}

static void open_plains(const char * list) {
    char * s = strdup(list);
    for (char * tok = strtok(s, ":"); tok != NULL; tok = strtok(NULL, ":")) {
        if (g_n_plains == 64) {
            fprintf(stderr, "at most 64 files\n");
            exit(2);
        }
        int fd = open(tok, O_RDONLY | O_DIRECT);
        struct stat st;
        if (fd < 0 || fstat(fd, &st) != 0) {
            fprintf(stderr, "cannot open %s: %s\n", tok, strerror(errno));
            exit(2);
        }
        if ((uint64_t) st.st_size < 2 * O.record_bytes + ALIGN) {
            fprintf(stderr, "%s: smaller than one record\n", tok);
            exit(2);
        }
        plainfile_t * p = &g_plains[g_n_plains++];
        p->fd   = fd;
        p->size = (uint64_t) st.st_size;
        snprintf(p->path, sizeof(p->path), "%s", tok);
    }
    free(s);
    O.record_bytes = (O.record_bytes + ALIGN - 1) / ALIGN * ALIGN;
    if (O.interleave > 0 && O.interleave < O.chunk) {
        O.interleave = O.chunk;  // a unit holds whole chunks
    }
    O.interleave = O.interleave / ALIGN * ALIGN;
    g_max_span   = O.record_bytes;
    g_max_tasks  = (O.record_bytes + O.chunk - 1) / O.chunk + (O.interleave ? O.record_bytes / O.interleave + 1 : 0);
    g_mean_record  = (double) O.record_bytes;
}

// ------------------------------------------------------------------ tasks, loads, queues

struct load;

typedef struct {
    int           fd;  // -1: from the network
    uint32_t      len, need;
    uint64_t      off;
    uint8_t *     dst;
    struct load * ld;
    int64_t       t_enq;
} task_t;

typedef struct load {
    pthread_mutex_t mtx;
    pthread_cond_t  cv;
    int             pending, failed;
} load_t;

typedef struct {
    pthread_mutex_t mtx;
    pthread_cond_t  cv;
    task_t *        buf;
    size_t          cap, head, n;
    bool            stop;
} queue_t;

static queue_t g_qfile, g_qnet;

static void q_init(queue_t * q, size_t cap) {
    pthread_mutex_init(&q->mtx, NULL);
    pthread_cond_init(&q->cv, NULL);
    q->buf = calloc(cap, sizeof(task_t));
    q->cap = cap;
}

static void q_push_many(queue_t * q, const task_t * t, size_t n) {
    if (n == 0) {
        return;
    }
    pthread_mutex_lock(&q->mtx);
    if (q->n + n > q->cap) {
        pthread_mutex_unlock(&q->mtx);
        fprintf(stderr, "queue overflow\n");
        _exit(4);
    }
    for (size_t i = 0; i < n; i++) {
        q->buf[(q->head + q->n + i) % q->cap] = t[i];
    }
    q->n += n;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mtx);
}

// blocking pop of up to max tasks (at least one); false once the queue is stopped and empty
static size_t q_pop(queue_t * q, task_t * out, size_t max, bool block) {
    pthread_mutex_lock(&q->mtx);
    while (block && q->n == 0 && !q->stop) {
        pthread_cond_wait(&q->cv, &q->mtx);
    }
    size_t k = 0;
    while (k < max && q->n > 0) {
        out[k++] = q->buf[q->head];
        q->head  = (q->head + 1) % q->cap;
        q->n--;
    }
    pthread_mutex_unlock(&q->mtx);
    return k;
}

static void q_stop(queue_t * q) {
    pthread_mutex_lock(&q->mtx);
    q->stop = true;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mtx);
}

static void task_done(const task_t * t, bool ok) {
    load_t * ld = t->ld;
    pthread_mutex_lock(&ld->mtx);
    ld->failed = ld->failed || !ok;
    if (--ld->pending == 0) {
        pthread_cond_signal(&ld->cv);
    }
    pthread_mutex_unlock(&ld->mtx);
}

// ------------------------------------------------------------------ readers (the stripe)

typedef struct {
    pthread_t th;
    samples_t svc, tot;
} reader_t;

static void * reader_main(void * arg) {
    reader_t * r = arg;
    task_t     t;
    while (q_pop(&g_qfile, &t, 1, true) == 1) {
        const int64_t t0  = now_ns();
        uint32_t      got = 0;
        bool          ok  = true;
        while (got < t.need) {
            ssize_t n = pread(t.fd, t.dst + got, t.len - got, (off_t) (t.off + got));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                ok = false;
                fail_once("pread fd %d off %llu len %u: %s", t.fd, (unsigned long long) t.off, t.len,
                          n < 0 ? strerror(errno) : "end of file");
                break;
            }
            got += (uint32_t) n;
        }
        const int64_t t1 = now_ns();
        atomic_fetch_add(&g_bytes_file, got);
        atomic_fetch_add(&g_chunks_file, 1);
        if (in_window(t1)) {
            samples_add(&r->svc, t1 - t0);
            samples_add(&r->tot, t1 - t.t_enq);
        }
        task_done(&t, ok);
    }
    return NULL;
}

// ------------------------------------------------------------------ network connections

typedef struct {
    pthread_t       th;
    int             fd;
    samples_t       svc, tot;
    struct a1_hello hello;
    char            local[64], peer[64];
    unsigned long long bytes;
} conn_t;

static atomic_int g_conns_live;
static conn_t *   g_conns;

static int send_all(int fd, const void * p, size_t n) {
    const uint8_t * b = p;
    while (n > 0) {
        ssize_t w = send(fd, b, n, MSG_NOSIGNAL);
        if (w < 0 && errno == EINTR) {
            continue;
        }
        if (w <= 0) {
            return -1;
        }
        b += w;
        n -= (size_t) w;
    }
    return 0;
}

static int recv_all(int fd, void * p, size_t n) {
    uint8_t * b = p;
    while (n > 0) {
        ssize_t r = recv(fd, b, n, MSG_WAITALL);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r <= 0) {
            return -1;
        }
        b += r;
        n -= (size_t) r;
    }
    return 0;
}

static void addr_str(int fd, bool peer, char * out, size_t n) {
    struct sockaddr_in a;
    socklen_t          l = sizeof(a);
    if ((peer ? getpeername(fd, (struct sockaddr *) &a, &l) : getsockname(fd, (struct sockaddr *) &a, &l)) != 0) {
        snprintf(out, n, "?");
        return;
    }
    char ip[INET_ADDRSTRLEN];
    inet_ntop(AF_INET, &a.sin_addr, ip, sizeof(ip));
    snprintf(out, n, "%s:%u", ip, (unsigned) ntohs(a.sin_port));
}

static int net_hello(conn_t * c, int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    // a reply deadline: on 12-22 the Mac reset its flows locally during a Thunderbolt link event
    // (RST in on its side, nothing on the wire), and the reader waited on six dead connections
    struct timeval tv = { (time_t) O.reply_timeout, (suseconds_t) ((O.reply_timeout - (double) (time_t) O.reply_timeout) * 1e6) };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    c->fd = fd;
    addr_str(fd, false, c->local, sizeof(c->local));
    addr_str(fd, true, c->peer, sizeof(c->peer));
    struct a1_req rq = { A1_REQ, A1_OP_HELLO, 0, 0, 0 };
    struct a1_rsp rs;
    if (send_all(fd, &rq, sizeof(rq)) != 0 || recv_all(fd, &rs, sizeof(rs)) != 0 || rs.magic != A1_RSP ||
        rs.length != sizeof(struct a1_hello) || recv_all(fd, &c->hello, sizeof(c->hello)) != 0 ||
        c->hello.version != A1_VERSION) {
        fprintf(stderr, "hello with %s failed\n", c->peer);
        close(fd);
        return -1;
    }
    return 0;
}

static int hold_to_dev(int fd) {
    if (O.bind_dev != NULL &&
        setsockopt(fd, SOL_SOCKET, SO_BINDTODEVICE, O.bind_dev, (socklen_t) strlen(O.bind_dev) + 1) != 0) {
        fprintf(stderr, "SO_BINDTODEVICE %s: %s\n", O.bind_dev, strerror(errno));
        return -1;
    }
    return 0;
}

static int net_dial(conn_t * c) {
    struct addrinfo hints = { 0 }, * res = NULL;
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    char port[16];
    snprintf(port, sizeof(port), "%d", O.port);
    if (getaddrinfo(O.host, port, &hints, &res) != 0 || res == NULL) {
        fprintf(stderr, "cannot resolve %s\n", O.host);
        return -1;
    }
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (hold_to_dev(fd) != 0 || connect(fd, res->ai_addr, res->ai_addrlen) != 0) {
        fprintf(stderr, "connect %s:%d: %s\n", O.host, O.port, strerror(errno));
        freeaddrinfo(res);
        close(fd);
        return -1;
    }
    freeaddrinfo(res);
    return net_hello(c, fd);
}

// listen mode: the sender dials in, one connection at a time (it dials the next after our HELLO on
// the last); the listener closes before the last HELLO, so no extra connection waits in its backlog
static int net_accept_all(conn_t * conns, int n) {
    struct sockaddr_in sa;
    char               host[64];
    const char *       colon = strrchr(O.listen_at, ':');
    if (colon == NULL || (size_t) (colon - O.listen_at) >= sizeof(host)) {
        fprintf(stderr, "--listen wants ADDR:PORT\n");
        return -1;
    }
    memcpy(host, O.listen_at, (size_t) (colon - O.listen_at));
    host[colon - O.listen_at] = '\0';
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port   = htons((uint16_t) atoi(colon + 1));
    int one = 1, ls = socket(AF_INET, SOCK_STREAM, 0);
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (inet_pton(AF_INET, host, &sa.sin_addr) != 1 || hold_to_dev(ls) != 0 ||
        bind(ls, (struct sockaddr *) &sa, sizeof(sa)) != 0 || listen(ls, 4) != 0) {
        fprintf(stderr, "listen %s: %s\n", O.listen_at, strerror(errno));
        return -1;
    }
    for (int i = 0; i < n; i++) {
        struct pollfd p = { ls, POLLIN, 0 };
        if (poll(&p, 1, 60000) != 1) {
            fprintf(stderr, "the sender did not dial in to %s within 60 s (connection %d of %d)\n", O.listen_at, i + 1, n);
            close(ls);
            return -1;
        }
        int fd = accept(ls, NULL, NULL);
        if (fd < 0) {
            fprintf(stderr, "accept: %s\n", strerror(errno));
            close(ls);
            return -1;
        }
        if (i == n - 1) {
            close(ls);
        }
        if (net_hello(&conns[i], fd) != 0) {
            if (i < n - 1) {
                close(ls);
            }
            return -1;
        }
    }
    return 0;
}

// the sender's counters as its JSON text (malloc'd), or NULL
static char * net_stats(int fd) {
    struct a1_req rq = { A1_REQ, A1_OP_STATS, 0, 0, 0 };
    struct a1_rsp rs;
    if (send_all(fd, &rq, sizeof(rq)) != 0 || recv_all(fd, &rs, sizeof(rs)) != 0 || rs.magic != A1_RSP ||
        rs.length == 0 || rs.length > 65536) {
        return NULL;
    }
    char * js = calloc(1, rs.length + 1);
    if (recv_all(fd, js, rs.length) != 0) {
        free(js);
        return NULL;
    }
    return js;
}

// fail every task still queued for the network: called when the last connection is lost, so no
// load waits forever on a chunk nobody will fetch
static void drain_net_failed(void) {
    task_t t;
    while (q_pop(&g_qnet, &t, 1, false) == 1) {
        task_done(&t, false);
    }
}

static void * conn_main(void * arg) {
    conn_t *  c = arg;
    task_t    infl[MAX_DEPTH];
    uint64_t  itag[MAX_DEPTH];
    int64_t   isent[MAX_DEPTH];
    size_t    ih = 0, in = 0;
    uint64_t  tag = 1;
    const int depth = O.depth;
    bool      ok = true;
    for (;;) {
        task_t got[MAX_DEPTH];
        size_t k = q_pop(&g_qnet, got, (size_t) depth - in, in == 0);
        if (k == 0 && in == 0) {
            break;  // stopped and drained
        }
        if (k > 0) {
            struct a1_req rq[MAX_DEPTH];
            for (size_t j = 0; j < k; j++) {
                rq[j] = (struct a1_req) { A1_REQ, A1_OP_DATA, tag, got[j].off, got[j].len };
                const size_t s = (ih + in + j) % MAX_DEPTH;
                infl[s]       = got[j];
                itag[s]       = tag++;
            }
            if (send_all(c->fd, rq, k * sizeof(struct a1_req)) != 0) {
                fail_once("send to %s: %s", c->peer, strerror(errno));
                for (size_t j = 0; j < k; j++) {
                    task_done(&got[j], false);
                }
                ok = false;
                break;
            }
            const int64_t ts = now_ns();
            for (size_t j = 0; j < k; j++) {
                isent[(ih + in + j) % MAX_DEPTH] = ts;
            }
            in += k;
        }
        struct a1_rsp rs;
        task_t *      t = &infl[ih];
        errno           = 0;  // a framing failure must not report a stale errno
        if (recv_all(c->fd, &rs, sizeof(rs)) != 0 || rs.magic != A1_RSP || rs.tag != itag[ih] ||
            rs.length != t->len || recv_all(c->fd, t->dst, t->len) != 0) {
            fail_once("reply from %s: %s", c->peer,
                      errno == EAGAIN || errno == EWOULDBLOCK ? "no reply within the deadline (the link died?)"
                      : errno                                 ? strerror(errno)
                                                              : "framing");
            ok = false;
            break;
        }
        const int64_t t1 = now_ns();
        uint64_t      w0, w1;
        memcpy(&w0, t->dst, 8);
        memcpy(&w1, t->dst + t->len - 8, 8);
        if (w0 != a1_word(c->hello.seed, rs.boff / 8) || w1 != a1_word(c->hello.seed, (rs.boff + t->len - 8) / 8)) {
            atomic_fetch_add(&g_mismatch, 1);
        }
        c->bytes += t->len;
        atomic_fetch_add(&g_bytes_net, t->len);
        atomic_fetch_add(&g_chunks_net, 1);
        if (in_window(t1)) {
            samples_add(&c->svc, t1 - isent[ih]);
            samples_add(&c->tot, t1 - t->t_enq);
        }
        task_done(t, true);
        ih = (ih + 1) % MAX_DEPTH;
        in--;
    }
    if (!ok) {
        for (; in > 0; in--, ih = (ih + 1) % MAX_DEPTH) {
            task_done(&infl[ih], false);
        }
        if (atomic_fetch_sub(&g_conns_live, 1) == 1) {
            drain_net_failed();
        }
    } else {
        atomic_fetch_sub(&g_conns_live, 1);
        if (c != &g_conns[0]) {  // the first one stays open for the closing STATS (main)
            struct a1_req bye = { A1_REQ, A1_OP_BYE, 0, 0, 0 };
            send_all(c->fd, &bye, sizeof(bye));
            close(c->fd);
            c->fd = -1;
        }
        return NULL;
    }
    close(c->fd);
    c->fd = -1;
    return NULL;
}

// ------------------------------------------------------------------ workers (the in-flight loads)

typedef struct {
    pthread_t th;
    int       pool;  // 0: A, 1: B (network only)
    double    share;
    uint64_t  rng;
    uint8_t * buf;
    task_t *  tasks, * ftasks, * ntasks;
    samples_t lat;
    unsigned long long loads, net_chunks, file_chunks;
} worker_t;

// one record's chunk tasks into w->tasks, the way load_packed cuts a record
static size_t build_record(worker_t * w, load_t * ld) {
    size_t n = 0;
    if (g_n_packs > 0) {
        const packfile_t *        pk = &g_packs[rng_next(&w->rng) % (uint64_t) g_n_packs];
        const uint32_t            x  = (uint32_t) (rng_next(&w->rng) % pk->n_expert);
        const struct pack_piece * px = &pk->index[(size_t) x * pk->nk];
        for (uint32_t k = 0; k < pk->nk; k++) {
            const uint64_t span = ((uint64_t) px[k].size + ALIGN - 1) / ALIGN * ALIGN;
            const uint64_t boff = px[k].off - px[0].off;
            for (uint64_t c = 0; c < span; c += O.chunk) {
                const uint64_t len  = span - c < O.chunk ? span - c : O.chunk;
                const uint64_t need = (uint64_t) px[k].size - c < len ? (uint64_t) px[k].size - c : len;
                w->tasks[n++] = (task_t) { pk->fd, (uint32_t) len, (uint32_t) need, px[k].off + c, w->buf + boff + c, ld, 0 };
            }
        }
    } else if (O.interleave == 0) {
        const plainfile_t * p    = &g_plains[rng_next(&w->rng) % (uint64_t) g_n_plains];
        const uint64_t      base = rng_next(&w->rng) % ((p->size - O.record_bytes) / ALIGN) * ALIGN;
        for (uint64_t c = 0; c < O.record_bytes; c += O.chunk) {
            const uint64_t len = O.record_bytes - c < O.chunk ? O.record_bytes - c : O.chunk;
            w->tasks[n++] = (task_t) { p->fd, (uint32_t) len, (uint32_t) len, base + c, w->buf + c, ld, 0 };
        }
    } else {
        // the record over every file in turn, a unit each, from a random place in each file: the files
        // (one or more a drive) read as the members of a RAID0 with that chunk, so every record keeps
        // every drive busy, as the stripe's own records do
        const uint64_t u = O.interleave, nf = (uint64_t) g_n_plains;
        const uint64_t per_file = (O.record_bytes / u / nf + 1) * u;
        uint64_t       base[64];
        for (uint64_t f = 0; f < nf; f++) {
            base[f] = rng_next(&w->rng) % ((g_plains[f].size - per_file) / ALIGN) * ALIGN;
        }
        for (uint64_t at = 0, k = 0; at < O.record_bytes; at += u, k++) {
            const uint64_t f    = k % nf;
            const uint64_t ulen = O.record_bytes - at < u ? O.record_bytes - at : u;
            for (uint64_t c = 0; c < ulen; c += O.chunk) {
                const uint64_t len = ulen - c < O.chunk ? ulen - c : O.chunk;
                w->tasks[n++] = (task_t) { g_plains[f].fd, (uint32_t) len, (uint32_t) len, base[f] + (k / nf) * u + c,
                                           w->buf + at + c, ld, 0 };
            }
        }
    }
    return n;
}

static void * worker_main(void * arg) {
    worker_t * w = arg;
    load_t     ld;
    pthread_mutex_init(&ld.mtx, NULL);
    pthread_cond_init(&ld.cv, NULL);
    while (!atomic_load(&g_stop_issue) && !atomic_load(&g_failed)) {
        const size_t n   = build_record(w, &ld);
        double       acc = rng_unit(&w->rng);  // a random phase, so a share's chunks fall anywhere in the record
        size_t       nf = 0, nn = 0;
        for (size_t i = 0; i < n; i++) {
            acc += w->share;
            if (acc >= 1.0) {
                acc -= 1.0;
                w->tasks[i].fd = -1;
                w->ntasks[nn++] = w->tasks[i];
            } else {
                w->ftasks[nf++] = w->tasks[i];
            }
        }
        ld.pending = (int) n;
        ld.failed  = 0;
        const int64_t t0 = now_ns();
        for (size_t i = 0; i < nf; i++) {
            w->ftasks[i].t_enq = t0;
        }
        for (size_t i = 0; i < nn; i++) {
            w->ntasks[i].t_enq = t0;
        }
        q_push_many(&g_qfile, w->ftasks, nf);
        q_push_many(&g_qnet, w->ntasks, nn);
        pthread_mutex_lock(&ld.mtx);
        while (ld.pending > 0) {
            pthread_cond_wait(&ld.cv, &ld.mtx);
        }
        pthread_mutex_unlock(&ld.mtx);
        const int64_t t1 = now_ns();
        if (ld.failed) {
            fail_once("a load failed (pool %c)", w->pool ? 'B' : 'A');
            break;
        }
        w->file_chunks += nf;
        w->net_chunks += nn;
        if (in_window(t1)) {
            samples_add(&w->lat, t1 - t0);
            w->loads++;
            atomic_fetch_add(w->pool ? &g_loads_b : &g_loads_a, 1);
        }
    }
    return NULL;
}

// ------------------------------------------------------------------ snapshots

typedef struct {
    double   t;
    uint64_t cpu[10];
    struct rusage ru;
    double   th_readers, th_conns, th_workers;
    char *   diskstats, * netstats;
} snap_t;

static char * json_escape_lines(const char * s) {
    size_t n = strlen(s);
    char * o = malloc(2 * n + 1), * p = o;
    for (; *s; s++) {
        if (*s == '\n') {
            *p++ = '\\';
            *p++ = 'n';
        } else if (*s == '"' || *s == '\\') {
            *p++ = '\\';
            *p++ = *s;
        } else {
            *p++ = *s;
        }
    }
    *p = '\0';
    return o;
}

static char * read_diskstats(void) {
    FILE * f = fopen("/proc/diskstats", "r");
    char   line[512], * out = calloc(1, 65536);
    size_t used = 0;
    while (f && fgets(line, sizeof(line), f)) {
        unsigned maj, min;
        char     name[64];
        if (sscanf(line, "%u %u %63s", &maj, &min, name) != 3) {
            continue;
        }
        const bool whole_nvme = strncmp(name, "nvme", 4) == 0 && strchr(name + 4, 'p') == NULL;
        if (whole_nvme || strncmp(name, "md", 2) == 0) {
            used += (size_t) snprintf(out + used, 65536 - used, "%s", line);
        }
    }
    if (f) {
        fclose(f);
    }
    char * e = json_escape_lines(out);
    free(out);
    return e;
}

static char * read_netstats(void) {
    DIR *           d = opendir("/sys/class/net");
    struct dirent * e;
    char *          out  = calloc(1, 65536);
    size_t          used = 0;
    while (d && (e = readdir(d)) != NULL) {
        if (e->d_name[0] == '.') {
            continue;
        }
        unsigned long long v[4] = { 0 };
        const char *       k[4] = { "rx_bytes", "tx_bytes", "rx_packets", "tx_packets" };
        for (int i = 0; i < 4; i++) {
            char path[512];
            snprintf(path, sizeof(path), "/sys/class/net/%s/statistics/%s", e->d_name, k[i]);
            FILE * f = fopen(path, "r");
            if (f) {
                if (fscanf(f, "%llu", &v[i]) != 1) {
                    v[i] = 0;
                }
                fclose(f);
            }
        }
        used += (size_t) snprintf(out + used, 65536 - used, "%s %llu %llu %llu %llu\n", e->d_name, v[0], v[1], v[2], v[3]);
    }
    if (d) {
        closedir(d);
    }
    char * j = json_escape_lines(out);
    free(out);
    return j;
}

static double thread_cpu(pthread_t th) {
    clockid_t       cid;
    struct timespec ts;
    if (pthread_getcpuclockid(th, &cid) != 0 || clock_gettime(cid, &ts) != 0) {
        return 0;
    }
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static reader_t * g_readers;
static worker_t * g_workers;
static int        g_n_readers, g_n_conns, g_n_workers;

static void take_snap(snap_t * s) {
    s->t = now_ns() * 1e-9;
    FILE * f = fopen("/proc/stat", "r");
    char   tag[16];
    memset(s->cpu, 0, sizeof(s->cpu));
    if (f) {
        if (fscanf(f, "%15s %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu", tag, &s->cpu[0], &s->cpu[1], &s->cpu[2], &s->cpu[3],
                   &s->cpu[4], &s->cpu[5], &s->cpu[6], &s->cpu[7], &s->cpu[8], &s->cpu[9]) < 8) {
            memset(s->cpu, 0, sizeof(s->cpu));
        }
        fclose(f);
    }
    getrusage(RUSAGE_SELF, &s->ru);
    s->th_readers = s->th_conns = s->th_workers = 0;
    for (int i = 0; i < g_n_readers; i++) {
        s->th_readers += thread_cpu(g_readers[i].th);
    }
    for (int i = 0; i < g_n_conns; i++) {
        s->th_conns += thread_cpu(g_conns[i].th);
    }
    for (int i = 0; i < g_n_workers; i++) {
        s->th_workers += thread_cpu(g_workers[i].th);
    }
    s->diskstats = read_diskstats();
    s->netstats  = read_netstats();
}

static void put_snap(FILE * f, const char * name, const snap_t * s) {
    fprintf(f, "\"%s\": {\"t\": %.6f, \"proc_stat_cpu\": [", name, s->t);
    for (int i = 0; i < 10; i++) {
        fprintf(f, "%s%lu", i ? ", " : "", (unsigned long) s->cpu[i]);
    }
    fprintf(f,
            "], \"ru_user_s\": %.6f, \"ru_sys_s\": %.6f, \"thread_cpu_s\": {\"readers\": %.6f, \"conns\": %.6f, "
            "\"workers\": %.6f}, \"diskstats\": \"%s\", \"netstats\": \"%s\"}",
            s->ru.ru_utime.tv_sec + s->ru.ru_utime.tv_usec * 1e-6, s->ru.ru_stime.tv_sec + s->ru.ru_stime.tv_usec * 1e-6,
            s->th_readers, s->th_conns, s->th_workers, s->diskstats, s->netstats);
}

static void put_pct(FILE * f, const char * name, samples_t * all, bool last) {
    fprintf(f, "\"%s\": ", name);
    if (all->n == 0) {
        fprintf(f, "null%s\n", last ? "" : ",");
        return;
    }
    qsort(all->v, all->n, sizeof(uint64_t), cmp_u64);
    double sum = 0;
    for (size_t i = 0; i < all->n; i++) {
        sum += (double) all->v[i];
    }
    const double ps[5] = { 50, 90, 99, 99.9, 99.99 };
    const char * pn[5] = { "p50", "p90", "p99", "p99_9", "p99_99" };
    fprintf(f, "{\"n\": %zu, \"mean_us\": %.3f, \"min_us\": %.3f", all->n, sum / all->n / 1e3, all->v[0] / 1e3);
    for (int i = 0; i < 5; i++) {
        size_t k = (size_t) ceil(ps[i] / 100.0 * (double) all->n);
        k        = k < 1 ? 1 : (k > all->n ? all->n : k);
        fprintf(f, ", \"%s_us\": %.3f", pn[i], all->v[k - 1] / 1e3);
    }
    fprintf(f, ", \"max_us\": %.3f}%s\n", all->v[all->n - 1] / 1e3, last ? "" : ",");
}

static void merge(samples_t * dst, const samples_t * src) {
    for (size_t i = 0; i < src->n; i++) {
        samples_add(dst, (int64_t) src->v[i]);
    }
}

static void on_alarm(int sig) {
    (void) sig;
    static const char msg[] = "a1_read: watchdog: the arm did not finish in time\n";
    if (write(2, msg, sizeof(msg) - 1) < 0) {
        _exit(3);
    }
    _exit(3);
}

static void sleep_s(double s) {
    struct timespec ts = { (time_t) s, (long) ((s - (double) (time_t) s) * 1e9) };
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
    }
}

static void usage(void) {
    fprintf(stderr,
            "usage: a1_read (--pack-dir D | --files a:b [--record-kib K] [--interleave-kib U]) [--chunk-kib 128]\n"
            "               [--readers 32]\n"
            "               [--loads 12] [--share F] [--net-loads M] [--host H --port P --conns C --depth D\n"
            "               --bind-dev IF --reply-timeout 15] [--warmup 2] [--seconds 20] [--seed S] --label L --out F.json\n");
    exit(2);
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        const char * v = i + 1 < argc ? argv[i + 1] : NULL;
        if (v == NULL) {
            usage();
        }
        if (!strcmp(a, "--pack-dir")) {
            O.pack_dir = v;
        } else if (!strcmp(a, "--files")) {
            O.files = v;
        } else if (!strcmp(a, "--record-kib")) {
            O.record_bytes = strtoull(v, NULL, 10) * 1024;
        } else if (!strcmp(a, "--interleave-kib")) {
            O.interleave = strtoull(v, NULL, 10) * 1024;
        } else if (!strcmp(a, "--chunk-kib")) {
            O.chunk = (uint32_t) strtoul(v, NULL, 10) * 1024;
        } else if (!strcmp(a, "--readers")) {
            O.readers = atoi(v);
        } else if (!strcmp(a, "--loads")) {
            O.loads = atoi(v);
        } else if (!strcmp(a, "--share")) {
            O.share = atof(v);
        } else if (!strcmp(a, "--net-loads")) {
            O.net_loads = atoi(v);
        } else if (!strcmp(a, "--host")) {
            O.host = v;
        } else if (!strcmp(a, "--port")) {
            O.port = atoi(v);
        } else if (!strcmp(a, "--listen")) {
            O.listen_at = v;
        } else if (!strcmp(a, "--bind-dev")) {
            O.bind_dev = v;
        } else if (!strcmp(a, "--conns")) {
            O.conns = atoi(v);
        } else if (!strcmp(a, "--depth")) {
            O.depth = atoi(v);
        } else if (!strcmp(a, "--reply-timeout")) {
            O.reply_timeout = atof(v);
        } else if (!strcmp(a, "--warmup")) {
            O.warmup = atof(v);
        } else if (!strcmp(a, "--seconds")) {
            O.seconds = atof(v);
        } else if (!strcmp(a, "--seed")) {
            O.seed = strtoull(v, NULL, 10);
        } else if (!strcmp(a, "--label")) {
            O.label = v;
        } else if (!strcmp(a, "--out")) {
            O.out = v;
        } else {
            usage();
        }
        i++;
    }
    const bool uses_net  = O.net_loads > 0 || O.share > 0;
    const bool uses_file = O.loads > 0 && O.share < 1.0;
    if (!O.label || !O.out || (!O.pack_dir == !O.files) || O.chunk < ALIGN || O.chunk % ALIGN || O.share < 0 ||
        O.share > 1 || O.loads < 0 || O.net_loads < 0 || O.loads + O.net_loads == 0 || O.depth < 1 ||
        O.depth > MAX_DEPTH || O.reply_timeout < 1 || O.conns < 1 || O.conns > MAX_CONNS || O.seconds <= 0 || O.seconds + O.warmup > 60 ||
        (uses_net && !O.listen_at == !(O.host && O.port > 0))) {
        usage();  // an arm lasts at most 60 s
    }
    signal(SIGPIPE, SIG_IGN);
    signal(SIGALRM, on_alarm);
    alarm((unsigned) (O.warmup + O.seconds + 90));

    if (O.pack_dir) {
        open_packs(O.pack_dir);
    } else {
        open_plains(O.files);
    }
    const int n_workers = O.loads + O.net_loads;
    q_init(&g_qfile, (size_t) n_workers * (g_max_tasks + MAX_TASKS_PER_PIECE_SLACK) + 16);
    q_init(&g_qnet, (size_t) n_workers * (g_max_tasks + MAX_TASKS_PER_PIECE_SLACK) + 16);

    g_n_conns = uses_net ? O.conns : 0;
    g_conns   = calloc((size_t) g_n_conns + 1, sizeof(conn_t));
    if (O.listen_at != NULL && g_n_conns > 0) {
        if (net_accept_all(g_conns, g_n_conns) != 0) {
            return 2;
        }
    } else {
        for (int i = 0; i < g_n_conns; i++) {
            if (net_dial(&g_conns[i]) != 0) {
                return 2;
            }
        }
    }
    atomic_store(&g_conns_live, g_n_conns);
    // the sender's counters before this arm, asked for before the connection threads own the sockets
    char *        sender0  = g_n_conns > 0 ? net_stats(g_conns[0].fd) : NULL;
    const int64_t t_sender0 = now_ns();
    g_n_readers = uses_file ? O.readers : 0;
    g_readers   = calloc((size_t) g_n_readers + 1, sizeof(reader_t));
    for (int i = 0; i < g_n_readers; i++) {
        pthread_create(&g_readers[i].th, NULL, reader_main, &g_readers[i]);
    }
    for (int i = 0; i < g_n_conns; i++) {
        pthread_create(&g_conns[i].th, NULL, conn_main, &g_conns[i]);
    }
    g_n_workers = n_workers;
    g_workers   = calloc((size_t) n_workers, sizeof(worker_t));
    for (int i = 0; i < n_workers; i++) {
        worker_t * w = &g_workers[i];
        w->pool      = i < O.loads ? 0 : 1;
        w->share     = w->pool ? 1.0 : O.share;
        w->rng       = O.seed * 0x9E3779B97F4A7C15ull + (uint64_t) i * 7919 + 1;
        w->buf       = aligned(g_max_span + 2 * ALIGN);
        w->tasks     = calloc(g_max_tasks + MAX_TASKS_PER_PIECE_SLACK, sizeof(task_t));
        w->ftasks    = calloc(g_max_tasks + MAX_TASKS_PER_PIECE_SLACK, sizeof(task_t));
        w->ntasks    = calloc(g_max_tasks + MAX_TASKS_PER_PIECE_SLACK, sizeof(task_t));
        if (!w->buf || !w->tasks || !w->ftasks || !w->ntasks) {
            fprintf(stderr, "out of memory\n");
            return 4;
        }
        pthread_create(&w->th, NULL, worker_main, w);
    }

    // the window
    sleep_s(O.warmup);
    snap_t s0, s1;
    take_snap(&s0);
    const int64_t ws = now_ns();
    atomic_store(&g_ws, ws);
    const unsigned long long bf0 = atomic_load(&g_bytes_file), bn0 = atomic_load(&g_bytes_net);
    const int    n_series = (int) (O.seconds / 0.5) + 2;
    double *     series   = calloc((size_t) n_series * 5, sizeof(double));
    int          ns       = 0;
    for (double next = 0.5; next <= O.seconds + 1e-9 && !atomic_load(&g_failed); next += 0.5) {
        const double el = (now_ns() - ws) * 1e-9;
        if (next > el) {
            sleep_s(next - el);
        }
        double * r = &series[5 * ns++];
        r[0]       = (now_ns() - ws) * 1e-9;
        r[1]       = (double) (atomic_load(&g_bytes_file) - bf0);
        r[2]       = (double) (atomic_load(&g_bytes_net) - bn0);
        r[3]       = (double) atomic_load(&g_loads_a);
        r[4]       = (double) atomic_load(&g_loads_b);
    }
    const int64_t we = now_ns();
    atomic_store(&g_we, we);
    const unsigned long long bf1 = atomic_load(&g_bytes_file), bn1 = atomic_load(&g_bytes_net);
    const unsigned long long cf1 = atomic_load(&g_chunks_file), cn1 = atomic_load(&g_chunks_net);
    take_snap(&s1);
    const unsigned long long la = atomic_load(&g_loads_a), lb = atomic_load(&g_loads_b);

    // stop: no new loads; the ones in flight finish; then the readers and connections drain
    atomic_store(&g_stop_issue, 1);
    for (int i = 0; i < n_workers; i++) {
        pthread_join(g_workers[i].th, NULL);
    }
    q_stop(&g_qfile);
    q_stop(&g_qnet);
    for (int i = 0; i < g_n_readers; i++) {
        pthread_join(g_readers[i].th, NULL);
    }
    for (int i = 0; i < g_n_conns; i++) {
        pthread_join(g_conns[i].th, NULL);
    }
    // the whole run's bytes (warm-up and drain included): what the interfaces' counters see
    const unsigned long long bf_run = atomic_load(&g_bytes_file), bn_run = atomic_load(&g_bytes_net);
    char *                   sender1   = NULL;
    const int64_t            t_sender1 = now_ns();
    if (g_n_conns > 0 && g_conns[0].fd >= 0) {
        sender1           = net_stats(g_conns[0].fd);
        struct a1_req bye = { A1_REQ, A1_OP_BYE, 0, 0, 0 };
        send_all(g_conns[0].fd, &bye, sizeof(bye));
        close(g_conns[0].fd);
    }

    samples_t fsvc = { 0 }, ftot = { 0 }, nsvc = { 0 }, ntot = { 0 }, lat_a = { 0 }, lat_b = { 0 };
    for (int i = 0; i < g_n_readers; i++) {
        merge(&fsvc, &g_readers[i].svc);
        merge(&ftot, &g_readers[i].tot);
    }
    for (int i = 0; i < g_n_conns; i++) {
        merge(&nsvc, &g_conns[i].svc);
        merge(&ntot, &g_conns[i].tot);
    }
    for (int i = 0; i < n_workers; i++) {
        merge(g_workers[i].pool ? &lat_b : &lat_a, &g_workers[i].lat);
    }

    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s.tmp", O.out);
    FILE * f = fopen(tmp, "w");
    if (f == NULL) {
        fprintf(stderr, "cannot write %s\n", tmp);
        return 2;
    }
    const double secs = (we - ws) * 1e-9;
    fprintf(f, "{\"label\": \"%s\", \"tool\": \"a1_read\", \"version\": %u,\n", O.label, A1_VERSION);
    fprintf(f,
            "\"args\": {\"source\": \"%s\", \"path\": \"%s\", \"record_bytes\": %llu, \"mean_record_bytes\": %.1f, "
            "\"max_span\": %llu, \"interleave\": %llu, \"chunk\": %u, \"readers\": %d, \"loads\": %d, \"share\": %.6f, \"net_loads\": %d, "
            "\"host\": \"%s\", \"port\": %d, \"bind_dev\": \"%s\", \"conns\": %d, \"depth\": %d, \"warmup\": %.3f, "
            "\"seconds\": %.3f, \"seed\": %llu, \"n_files\": %d},\n",
            O.pack_dir ? "pack" : "files", O.pack_dir ? O.pack_dir : O.files, (unsigned long long) O.record_bytes,
            g_mean_record, (unsigned long long) g_max_span, (unsigned long long) O.interleave, O.chunk, g_n_readers, O.loads, O.share, O.net_loads,
            O.host ? O.host : "", O.port, O.bind_dev ? O.bind_dev : "", g_n_conns, O.depth, O.warmup, O.seconds,
            (unsigned long long) O.seed, O.pack_dir ? g_n_packs : g_n_plains);
    fprintf(f,
            "\"window\": {\"seconds\": %.6f, \"bytes_file\": %llu, \"bytes_net\": %llu, \"loads_a\": %llu, "
            "\"loads_b\": %llu, \"chunks_file_at_end\": %llu, \"chunks_net_at_end\": %llu, \"payload_mismatch\": %llu, "
            "\"bytes_file_run\": %llu, \"bytes_net_run\": %llu},\n",
            secs, bf1 - bf0, bn1 - bn0, la, lb, cf1, cn1, (unsigned long long) atomic_load(&g_mismatch), bf_run, bn_run);
    fprintf(f, "\"conns\": [");
    for (int i = 0; i < g_n_conns; i++) {
        fprintf(f, "%s{\"local\": \"%s\", \"peer\": \"%s\", \"bytes\": %llu, \"sender_bound_if\": %u, \"sender_buffer\": %llu}",
                i ? ", " : "", g_conns[i].local, g_conns[i].peer, g_conns[i].bytes, g_conns[i].hello.bound_if,
                (unsigned long long) g_conns[i].hello.bufsize);
    }
    fprintf(f, "],\n\"sender_stats0\": %s,\n\"sender_stats1\": %s,\n\"sender_stats_seconds\": %.6f,\n",
            sender0 ? sender0 : "null", sender1 ? sender1 : "null", (t_sender1 - t_sender0) * 1e-9);
    fprintf(f, "\"series\": [");
    for (int i = 0; i < ns; i++) {
        const double * r = &series[5 * i];
        fprintf(f, "%s[%.4f, %.0f, %.0f, %.0f, %.0f]", i ? ", " : "", r[0], r[1], r[2], r[3], r[4]);
    }
    fprintf(f, "],\n\"latency\": {\n");
    put_pct(f, "file_chunk_read", &fsvc, false);
    put_pct(f, "file_chunk_total", &ftot, false);
    put_pct(f, "net_chunk_reply", &nsvc, false);
    put_pct(f, "net_chunk_total", &ntot, false);
    put_pct(f, "load_a", &lat_a, false);
    put_pct(f, "load_b", &lat_b, true);
    fprintf(f, "},\n\"clk_tck\": %ld, \"ncpu\": %ld,\n", sysconf(_SC_CLK_TCK), sysconf(_SC_NPROCESSORS_ONLN));
    put_snap(f, "snap0", &s0);
    fprintf(f, ",\n");
    put_snap(f, "snap1", &s1);
    char * err = json_escape_lines(g_err);
    fprintf(f, ",\n\"error\": %s%s%s}\n", g_err[0] ? "\"" : "", g_err[0] ? err : "null", g_err[0] ? "\"" : "");
    fclose(f);
    rename(tmp, O.out);
    printf("%s: file %.3f GB/s, net %.3f GB/s, loads A %llu B %llu in %.2f s%s%s\n", O.label, (bf1 - bf0) / secs / 1e9,
           (bn1 - bn0) / secs / 1e9, la, lb, secs, g_err[0] ? "; ERROR: " : "", g_err);
    return g_err[0] ? 1 : 0;
}
