// Keep every logical CPU out of its idle states without root: one SCHED_IDLE thread per CPU spinning on PAUSE.
// A CPU that always has something runnable never enters C1/C2/C3; an idle-class thread is preempted at once by any
// normal thread, and PAUSE leaves the core's resources to the hyperthread beside it. A test rig, 2026-11-28.
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
static volatile sig_atomic_t stop_flag;
static void on_signal(int s) { (void) s; stop_flag = 1; }
static void * spin(void * arg) {
    long cpu = (long) arg;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    struct sched_param sp = { 0 };
    if (sched_setscheduler(0, SCHED_IDLE, &sp) != 0) { perror("SCHED_IDLE"); }
    while (!stop_flag) { for (int i = 0; i < 2000; i++) { _mm_pause(); } }
    return NULL;
}
int main(void) {
    signal(SIGTERM, on_signal); signal(SIGINT, on_signal);
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    pthread_t * t = calloc((size_t) n, sizeof(*t));
    for (long i = 0; i < n; i++) { pthread_create(&t[i], NULL, spin, (void *) i); }
    fprintf(stderr, "keepawake: %ld idle-class spinners\n", n);
    for (long i = 0; i < n; i++) { pthread_join(t[i], NULL); }
    return 0;
}
