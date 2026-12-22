// Rung A1 of the rig + Mac split plan (2026-12-22): the Mac's byte sender. It serves synthetic bytes
// from one buffer in memory (no files, no GPU) to the rig's reader, a1_read.c, over the protocol in
// a1_proto.h: one thread a connection, requests answered in order.
//
//   a1_sender --dial 192.168.1.180:47640 --bound-if en0 [--source 192.168.1.209]
//   a1_sender --listen 192.168.1.209:47640 --bound-if en0
//             [--buffer-mib 256] [--max-life 3600] [--detach --pidfile F --log F]
//
// --dial (what the Mac uses): the sender opens the connections, outward, to the reader's listener,
// one at a time: it dials the next only after the reader has sent its first request on the last
// one (or that connection ended), and while nothing listens it retries every 250 ms. The reader takes
// as many connections as its arm wants and closes its listener. Dialing out because the Mac's
// application firewall prompts on its screen for an inbound connection to a binary that is not on
// its allow list (rung 0, 2026-12-22 14:11). macOS Local Network privacy lets a detached process
// reach the LAN only while the SSH session that started it is open (rung 0, 14:22): start it from a
// session that stays open until the sender exits (rung_a1.py does).
// --listen: the classic server, for a member the firewall allows.
//
// --bound-if holds every socket to that interface: IP_BOUND_IF on macOS (no route change, no admin),
// SO_BINDTODEVICE on Linux (the loopback smoke). It exits on SIGTERM or after --max-life seconds and
// removes its pid file. Memory: the buffer (at most 4096 MiB) and a thread stack a connection.
//
//   cc -O2 -Wall -o a1_sender a1_sender.c -lpthread
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _GNU_SOURCE
#endif
#include "a1_proto.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <net/if.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

static uint8_t *      g_buf;
static uint64_t       g_bufsize;
static uint64_t       g_seed = 0xA1A1A1A1u;
static char           g_bound_if[IF_NAMESIZE + 1];
static unsigned       g_bound_idx;
static const char *   g_pidfile;
static double         g_start;
static atomic_ullong  g_bytes, g_reqs, g_conns, g_conns_open, g_errors;
static volatile sig_atomic_t g_stop;

// dial mode: the connection the dialer waits on, until its first request or its end
static pthread_mutex_t g_dmtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_dcv  = PTHREAD_COND_INITIALIZER;
static uint64_t        g_pending_id;

static double now_s(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

static void logf_(const char * fmt, ...) {
    char   ts[32];
    time_t t = time(NULL);
    strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S", localtime(&t));
    va_list ap;
    va_start(ap, fmt);
    fprintf(stdout, "%s ", ts);
    vfprintf(stdout, fmt, ap);
    fprintf(stdout, "\n");
    fflush(stdout);
    va_end(ap);
}

static int hold_to_if(int fd) {
    if (g_bound_if[0] == '\0') {
        return 0;
    }
#if defined(__APPLE__)
    return setsockopt(fd, IPPROTO_IP, IP_BOUND_IF, &g_bound_idx, sizeof(g_bound_idx));
#else
    return setsockopt(fd, SOL_SOCKET, SO_BINDTODEVICE, g_bound_if, (socklen_t) strlen(g_bound_if) + 1);
#endif
}

static unsigned bound_readback(int fd) {
#if defined(__APPLE__)
    unsigned  idx = 0;
    socklen_t n   = sizeof(idx);
    if (g_bound_if[0] != '\0' && getsockopt(fd, IPPROTO_IP, IP_BOUND_IF, &idx, &n) == 0) {
        return idx;
    }
    return 0;
#else
    char      name[IF_NAMESIZE + 1] = { 0 };
    socklen_t n                     = sizeof(name);
    if (g_bound_if[0] != '\0' && getsockopt(fd, SOL_SOCKET, SO_BINDTODEVICE, name, &n) == 0 && name[0] != '\0') {
        return if_nametoindex(name);
    }
    return 0;
#endif
}

static int recv_all(int fd, void * p, size_t n) {
    uint8_t * b = p;
    while (n > 0) {
        ssize_t r = recv(fd, b, n, 0);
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

static int writev_all(int fd, struct iovec * iov, int n) {
    while (n > 0) {
        ssize_t w = writev(fd, iov, n);
        if (w < 0 && errno == EINTR) {
            continue;
        }
        if (w <= 0) {
            return -1;
        }
        while (n > 0 && (size_t) w >= iov->iov_len) {
            w -= (ssize_t) iov->iov_len;
            iov++;
            n--;
        }
        if (n > 0) {
            iov->iov_base = (uint8_t *) iov->iov_base + w;
            iov->iov_len -= (size_t) w;
        }
    }
    return 0;
}

static void addr_str(const struct sockaddr_in * a, char * out, size_t n) {
    char ip[INET_ADDRSTRLEN];
    inet_ntop(AF_INET, &a->sin_addr, ip, sizeof(ip));
    snprintf(out, n, "%s:%u", ip, (unsigned) ntohs(a->sin_port));
}

static int parse_addr(const char * s, struct sockaddr_in * sa) {
    char host[64];
    const char * colon = strrchr(s, ':');
    if (colon == NULL || (size_t) (colon - s) >= sizeof(host)) {
        return -1;
    }
    memcpy(host, s, (size_t) (colon - s));
    host[colon - s] = '\0';
    memset(sa, 0, sizeof(*sa));
    sa->sin_family = AF_INET;
    sa->sin_port   = htons((uint16_t) atoi(colon + 1));
    return inet_pton(AF_INET, host, &sa->sin_addr) == 1 && sa->sin_port != 0 ? 0 : -1;
}

static int stats_json(char * out, size_t n) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return snprintf(out, n,
                    "{\"bytes\": %llu, \"requests\": %llu, \"connections\": %llu, \"connections_open\": %llu, "
                    "\"errors\": %llu, \"cpu_user_s\": %.6f, \"cpu_sys_s\": %.6f, \"uptime_s\": %.3f, "
                    "\"bound_if\": \"%s\", \"bound_if_index\": %u, \"buffer_bytes\": %llu, \"pid\": %d}",
                    (unsigned long long) atomic_load(&g_bytes), (unsigned long long) atomic_load(&g_reqs),
                    (unsigned long long) atomic_load(&g_conns), (unsigned long long) atomic_load(&g_conns_open),
                    (unsigned long long) atomic_load(&g_errors), ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6,
                    ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6, now_s() - g_start, g_bound_if, g_bound_idx,
                    (unsigned long long) g_bufsize, (int) getpid());
}

typedef struct {
    int      fd;
    uint64_t id;
} conn_arg_t;

static void release_dialer(uint64_t id) {
    pthread_mutex_lock(&g_dmtx);
    if (g_pending_id == id) {
        g_pending_id = 0;
        pthread_cond_broadcast(&g_dcv);
    }
    pthread_mutex_unlock(&g_dmtx);
}

static void * conn_main(void * arg) {
    const conn_arg_t ca = *(conn_arg_t *) arg;
    free(arg);
    const int fd  = ca.fd;
    int       one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(__APPLE__)
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    int sndbuf = 4 << 20;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    // a dialed socket is held already (before its connect); an accepted one inherits nothing on Linux
    if (bound_readback(fd) != g_bound_idx && hold_to_if(fd) != 0) {
        logf_("conn %llu: could not hold the socket to %s: %s", (unsigned long long) ca.id, g_bound_if, strerror(errno));
    }
    struct sockaddr_in la, pa;
    socklen_t          ln = sizeof(la), pn = sizeof(pa);
    char               ls[64] = "?", ps[64] = "?";
    if (getsockname(fd, (struct sockaddr *) &la, &ln) == 0) {
        addr_str(&la, ls, sizeof(ls));
    }
    if (getpeername(fd, (struct sockaddr *) &pa, &pn) == 0) {
        addr_str(&pa, ps, sizeof(ps));
    }
    logf_("conn %llu open %s <-> %s bound_if_index=%u", (unsigned long long) ca.id, ls, ps, bound_readback(fd));
    unsigned long long bytes = 0, reqs = 0;
    struct a1_req      rq;
    const char *       why      = "closed by the peer";
    int                released = 0;
    while (!g_stop) {
        if (recv_all(fd, &rq, sizeof(rq)) != 0) {
            break;
        }
        if (!released) {
            release_dialer(ca.id);
            released = 1;
        }
        if (rq.magic != A1_REQ) {
            why = "bad magic";
            atomic_fetch_add(&g_errors, 1);
            break;
        }
        struct a1_rsp   rs = { A1_RSP, rq.op, rq.tag, 0, 0 };
        struct iovec    iov[2];
        char            js[1024];
        struct a1_hello h;
        if (rq.op == A1_OP_DATA) {
            if (rq.length == 0 || rq.length > A1_MAX_LEN || rq.length > g_bufsize) {
                why = "bad length";
                atomic_fetch_add(&g_errors, 1);
                break;
            }
            rs.length       = rq.length;
            rs.boff         = a1_boff(g_bufsize, rq.offset, rq.length);
            iov[1].iov_base = g_buf + rs.boff;
            iov[1].iov_len  = rq.length;
        } else if (rq.op == A1_OP_HELLO) {
            memset(&h, 0, sizeof(h));
            h.bufsize       = g_bufsize;
            h.seed          = g_seed;
            h.version       = A1_VERSION;
            h.bound_if      = bound_readback(fd);
            h.max_len       = A1_MAX_LEN;
            rs.length       = sizeof(h);
            iov[1].iov_base = &h;
            iov[1].iov_len  = sizeof(h);
        } else if (rq.op == A1_OP_STATS) {
            int n           = stats_json(js, sizeof(js));
            rs.length       = (uint64_t) n;
            iov[1].iov_base = js;
            iov[1].iov_len  = (size_t) n;
        } else if (rq.op == A1_OP_BYE) {
            why = "bye";
            break;
        } else {
            why = "unknown op";
            atomic_fetch_add(&g_errors, 1);
            break;
        }
        iov[0].iov_base = &rs;
        iov[0].iov_len  = sizeof(rs);
        if (writev_all(fd, iov, 2) != 0) {
            why = "send failed";
            atomic_fetch_add(&g_errors, 1);
            break;
        }
        if (rq.op == A1_OP_DATA) {
            bytes += rq.length;
            reqs++;
            atomic_fetch_add(&g_bytes, rq.length);
            atomic_fetch_add(&g_reqs, 1);
        }
    }
    close(fd);
    atomic_fetch_sub(&g_conns_open, 1);
    release_dialer(ca.id);
    logf_("conn %llu close %s <-> %s: %s; %llu bytes in %llu requests", (unsigned long long) ca.id, ls, ps, why, bytes,
          reqs);
    return NULL;
}

static int spawn_conn(int fd, uint64_t id) {
    conn_arg_t * a = malloc(sizeof(*a));
    if (a == NULL) {
        return -1;
    }
    a->fd = fd;
    a->id = id;
    atomic_fetch_add(&g_conns, 1);
    atomic_fetch_add(&g_conns_open, 1);
    pthread_t      th;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    const int rc = pthread_create(&th, &at, conn_main, a);
    pthread_attr_destroy(&at);
    if (rc != 0) {
        free(a);
        atomic_fetch_sub(&g_conns_open, 1);
        return -1;
    }
    return 0;
}

static void on_signal(int sig) {
    (void) sig;
    g_stop = 1;
}

static void sleep_s(double s) {
    struct timespec ts = { (time_t) s, (long) ((s - (double) (time_t) s) * 1e9) };
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR && !g_stop) {
    }
}

static void dial_loop(const struct sockaddr_in * rig, const struct sockaddr_in * src, double max_life) {
    uint64_t id = 0, failed = 0;
    int      last_err = 0;
    char     rs[64];
    addr_str(rig, rs, sizeof(rs));
    while (!g_stop && now_s() - g_start < max_life) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0 || hold_to_if(fd) != 0 || (src != NULL && bind(fd, (const struct sockaddr *) src, sizeof(*src)) != 0)) {
            logf_("dial socket setup: %s", strerror(errno));
            if (fd >= 0) {
                close(fd);
            }
            sleep_s(1.0);
            continue;
        }
        if (connect(fd, (const struct sockaddr *) rig, sizeof(*rig)) != 0) {
            const int e = errno;
            close(fd);
            failed++;
            if (e != last_err) {
                logf_("dial %s: %s (further failures of this kind are counted, not logged)", rs, strerror(e));
                last_err = e;
            }
            sleep_s(0.25);
            continue;
        }
        id++;
        logf_("dial %s: connection %llu after %llu failed dials", rs, (unsigned long long) id, (unsigned long long) failed);
        failed   = 0;
        last_err = 0;
        pthread_mutex_lock(&g_dmtx);
        g_pending_id = id;
        pthread_mutex_unlock(&g_dmtx);
        if (spawn_conn(fd, id) != 0) {
            close(fd);
            release_dialer(id);
            continue;
        }
        // the next dial waits for this connection's first request, or its end, or 30 s
        const double t0 = now_s();
        pthread_mutex_lock(&g_dmtx);
        while (g_pending_id == id && !g_stop && now_s() - t0 < 30.0) {
            struct timespec until;
            struct timeval  tv;
            gettimeofday(&tv, NULL);
            until.tv_sec  = tv.tv_sec + 1;
            until.tv_nsec = tv.tv_usec * 1000;
            pthread_cond_timedwait(&g_dcv, &g_dmtx, &until);
        }
        pthread_mutex_unlock(&g_dmtx);
    }
}

static void listen_loop(int ls, double max_life) {
    uint64_t id = 0;
    while (!g_stop && now_s() - g_start < max_life) {
        struct pollfd p = { ls, POLLIN, 0 };
        if (poll(&p, 1, 1000) <= 0) {
            continue;
        }
        int fd = accept(ls, NULL, NULL);
        if (fd >= 0 && spawn_conn(fd, ++id) != 0) {
            close(fd);
        }
    }
}

static void usage(void) {
    fprintf(stderr,
            "usage: a1_sender (--dial RIG:PORT [--source ADDR] | --listen ADDR:PORT) [--bound-if IF]\n"
            "                 [--buffer-mib 256] [--max-life 3600] [--detach --pidfile F --log F]\n");
    exit(2);
}

int main(int argc, char ** argv) {
    const char * dial = NULL, * listen_at = NULL, * source = NULL, * logpath = NULL;
    int          detach     = 0;
    double       max_life   = 3600;
    long         buffer_mib = 256;
    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        const char * v = i + 1 < argc ? argv[i + 1] : NULL;
        if (strcmp(a, "--detach") == 0) {
            detach = 1;
            continue;
        }
        if (v == NULL) {
            usage();
        }
        if (strcmp(a, "--dial") == 0) {
            dial = v;
        } else if (strcmp(a, "--listen") == 0) {
            listen_at = v;
        } else if (strcmp(a, "--source") == 0) {
            source = v;
        } else if (strcmp(a, "--bound-if") == 0) {
            snprintf(g_bound_if, sizeof(g_bound_if), "%s", v);
        } else if (strcmp(a, "--buffer-mib") == 0) {
            buffer_mib = atol(v);
        } else if (strcmp(a, "--max-life") == 0) {
            max_life = atof(v);
        } else if (strcmp(a, "--pidfile") == 0) {
            g_pidfile = v;
        } else if (strcmp(a, "--log") == 0) {
            logpath = v;
        } else {
            usage();
        }
        i++;
    }
    struct sockaddr_in peer, src, lsa;
    if ((dial == NULL) == (listen_at == NULL) || (dial && parse_addr(dial, &peer) != 0) ||
        (listen_at && parse_addr(listen_at, &lsa) != 0) || buffer_mib < 64 || buffer_mib > 4096 ||
        (detach && (!g_pidfile || !logpath))) {
        usage();
    }
    if (source != NULL) {
        memset(&src, 0, sizeof(src));
        src.sin_family = AF_INET;
        if (inet_pton(AF_INET, source, &src.sin_addr) != 1) {
            usage();
        }
    }
    if (g_bound_if[0] != '\0') {
        g_bound_idx = if_nametoindex(g_bound_if);
        if (g_bound_idx == 0) {
            fprintf(stderr, "no interface %s\n", g_bound_if);
            return 1;
        }
    }
    int ls = -1;
    if (listen_at != NULL) {
        int one = 1;
        ls      = socket(AF_INET, SOCK_STREAM, 0);
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (hold_to_if(ls) != 0 || bind(ls, (struct sockaddr *) &lsa, sizeof(lsa)) != 0 || listen(ls, 64) != 0) {
            fprintf(stderr, "listen %s: %s\n", listen_at, strerror(errno));
            return 1;
        }
    }
    if (detach) {
        int pfd[2];
        if (pipe(pfd) != 0) {
            return 1;
        }
        pid_t pid = fork();
        if (pid < 0) {
            return 1;
        }
        if (pid > 0) {
            close(pfd[1]);
            if (ls >= 0) {
                close(ls);
            }
            char    msg[32] = { 0 };
            ssize_t r       = read(pfd[0], msg, sizeof(msg) - 1);
            printf("{\"sender_pid\": %s, \"pidfile\": \"%s\", \"log\": \"%s\"}\n", r > 0 ? msg : "null", g_pidfile, logpath);
            fflush(stdout);
            return r > 0 ? 0 : 1;
        }
        close(pfd[0]);
        setsid();
        int dn = open("/dev/null", O_RDONLY);
        int lf = open(logpath, O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (dn < 0 || lf < 0) {
            _exit(1);
        }
        dup2(dn, 0);
        dup2(lf, 1);
        dup2(lf, 2);
        for (int fd = 3; fd < 256; fd++) {
            if (fd != ls && fd != pfd[1]) {
                close(fd);
            }
        }
        char tmp[1024];
        snprintf(tmp, sizeof(tmp), "%s.tmp", g_pidfile);
        FILE * f = fopen(tmp, "w");
        if (f == NULL) {
            _exit(1);
        }
        fprintf(f, "%d\n", (int) getpid());
        fclose(f);
        rename(tmp, g_pidfile);
        char msg[32];
        int  n = snprintf(msg, sizeof(msg), "%d", (int) getpid());
        if (write(pfd[1], msg, (size_t) n) != n) {
            _exit(1);
        }
        close(pfd[1]);
    }
    signal(SIGPIPE, SIG_IGN);
    struct sigaction act;
    memset(&act, 0, sizeof(act));
    act.sa_handler = on_signal;
    sigaction(SIGTERM, &act, NULL);
    sigaction(SIGINT, &act, NULL);

    g_bufsize = (uint64_t) buffer_mib << 20;
    g_buf     = malloc(g_bufsize);
    if (g_buf == NULL) {
        logf_("could not allocate %ld MiB", buffer_mib);
        return 1;
    }
    for (uint64_t k = 0; k < g_bufsize / 8; k++) {
        const uint64_t w = a1_word(g_seed, k);
        memcpy(g_buf + 8 * k, &w, 8);
    }
    g_start = now_s();
    logf_("start %s %s bound_if=%s index=%u buffer=%ld MiB max_life=%.0fs pid=%d", dial ? "dial" : "listen",
          dial ? dial : listen_at, g_bound_if[0] ? g_bound_if : "none", g_bound_idx, buffer_mib, max_life, (int) getpid());
    if (dial != NULL) {
        dial_loop(&peer, source ? &src : NULL, max_life);
    } else {
        listen_loop(ls, max_life);
    }
    char js[1024];
    stats_json(js, sizeof(js));
    logf_("exiting (%s): %s", g_stop ? "signal" : "max life", js);
    if (g_pidfile != NULL) {
        unlink(g_pidfile);
    }
    return 0;
}
