#pragma once
#ifndef KETTLE_SQ_PACER_H
#define KETTLE_SQ_PACER_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#if (defined(__linux__) || defined(__APPLE__)) && defined(__x86_64__)
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <cpuid.h>
#include <errno.h>
#include <immintrin.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/perf_event.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#ifndef PERF_FLAG_FD_CLOEXEC
#define PERF_FLAG_FD_CLOEXEC (1UL << 3)
#endif
#ifndef PERF_IOC_FLAG_GROUP
#define PERF_IOC_FLAG_GROUP (1U << 0)
#endif

enum kettle_sq_mode {
    KETTLE_SQ_UNINIT       = 0,
    KETTLE_SQ_DISABLED     = 1,
    KETTLE_SQ_RDPMC_PI     = 2,
    KETTLE_SQ_TSC_FALLBACK = 3
};

struct kettle_sq_global_cfg {
    int      inited;
    int      enabled;
    int      has_waitpkg;
    int      debug;
    int      workers;
    uint32_t pmu_type;
    uint64_t sq_raw_config;
    uint64_t tsc_hz;
    double   q_target_per_core;     /* default 47.4 * 1.15 / workers = 13.625 */
    double   kp_ticks_per_line;     /* proportional gain: TSC ticks / 4KiB / SQ line */
    double   ki_ticks_per_line;     /* integral gain: TSC ticks / 4KiB / SQ line / 16KiB */
    uint64_t max_delay_4kib_tsc;    /* retention floor clamp (default 8% overhead -> >=92% CPU) */
    uint64_t min_tpause_tsc;        /* minimum pause before issuing lfence+tpause (~35 ns) */
    uint64_t tsc_cycles_per_4kib;   /* fallback open-loop TSC rate pacer */
    uint64_t tsc_max_burst_cycles;
};

struct kettle_sq_tls {
    int                          mode;
    int                          fd_cyc;
    int                          fd_sq;
    struct perf_event_mmap_page *pc_cyc;
    struct perf_event_mmap_page *pc_sq;
    size_t                       pgsz;
    int                          has_prev;
    uint64_t                     prev_cyc;
    uint64_t                     prev_sq;
    double                       q_ema;
    double                       integ_ticks;
    uint64_t                     delay_per_4kib_tsc;
    uint64_t                     accum_delay_tsc;
    uint64_t                     overshoot_tsc;
    size_t                       accum_bytes;
    size_t                       sample_bytes;
    uint64_t                     tsc_next;          /* fallback TSC rate pacer state */
};

#if defined(__cplusplus)
#define KETTLE_SQ_TLS_ATTR thread_local
#else
#define KETTLE_SQ_TLS_ATTR _Thread_local
#endif

__attribute__((weak)) struct kettle_sq_global_cfg g_kettle_sq = {0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0, 0, 0, 0};
__attribute__((weak)) pthread_key_t               g_kettle_sq_key;
__attribute__((weak)) pthread_once_t              g_kettle_sq_key_once = PTHREAD_ONCE_INIT;
__attribute__((weak)) KETTLE_SQ_TLS_ATTR struct kettle_sq_tls tls_kettle_sq = {0, -1, -1, NULL, NULL, 0, 0, 0, 0, 0.0, 0.0, 0, 0, 0, 0, 0, 0};

static inline void kettle_sq_tls_destroy(void *arg) {
    struct kettle_sq_tls *t = (struct kettle_sq_tls *)arg;
    if (!t) return;
    if (t->pc_sq  && t->pc_sq  != MAP_FAILED) munmap(t->pc_sq,  t->pgsz);
    if (t->pc_cyc && t->pc_cyc != MAP_FAILED) munmap(t->pc_cyc, t->pgsz);
    if (t->fd_sq  >= 0) close(t->fd_sq);
    if (t->fd_cyc >= 0) close(t->fd_cyc);
    t->pc_sq = NULL; t->pc_cyc = NULL;
    t->fd_sq = -1;   t->fd_cyc = -1;
}

static inline void kettle_sq_make_key(void) {
    (void)pthread_key_create(&g_kettle_sq_key, kettle_sq_tls_destroy);
}

static inline uint64_t kettle_sq_detect_tsc_hz(void) {
#if defined(__APPLE__)
    uint64_t hz = 0;
    size_t sz = sizeof(hz);
    if (sysctlbyname("machdep.tsc.frequency", &hz, &sz, NULL, 0) == 0 && hz > 0) {
        return hz;
    }
#endif
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, NULL) >= 0x15) {
        __get_cpuid(0x15, &eax, &ebx, &ecx, &edx);
        if (eax && ebx) {
            uint64_t crystal = ecx ? (uint64_t)ecx : 24000000ULL;
            return (crystal * (uint64_t)ebx) / (uint64_t)eax;
        }
    }
    struct timespec t0, t1, req = {0, 2000000};
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t c0 = __rdtsc();
    nanosleep(&req, NULL);
    uint64_t c1 = __rdtsc();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ns = (double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec);
    return (ns > 0.0) ? (uint64_t)(((double)(c1 - c0) * 1e9) / ns) : 3000000000ULL;
}

static inline uint32_t kettle_sq_read_sysfs_u32(const char *path, uint32_t fallback) {
    FILE *f = fopen(path, "r");
    if (!f) return fallback;
    unsigned long v = fallback;
    if (fscanf(f, "%lu", &v) != 1) v = fallback;
    fclose(f);
    return (uint32_t)v;
}

static inline uint64_t kettle_sq_detect_raw_cfg(int is_hybrid) {
    const char *ov = getenv("KETTLE_SQ_RAW_CONFIG");
    if (ov && *ov) return (uint64_t)strtoull(ov, NULL, 0);
    if (is_hybrid) {
        /* Golden Cove / Raptor Cove / Redwood Cove: OFFCORE_REQUESTS_OUTSTANDING.DATA_RD */
        return 0x0820ULL; /* event=0x20, umask=0x08 */
    }
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        unsigned fam = ((eax >> 8) & 0xFu) + ((eax >> 20) & 0xFFu);
        unsigned mod = ((eax >> 4) & 0xFu) | (((eax >> 16) & 0xFu) << 4);
        if (fam == 6u && (mod == 0x97u || mod == 0x9Au || mod == 0xB7u || mod == 0xBAu || mod == 0xBFu)) {
            return 0x0820ULL; /* Alder/Raptor Cove */
        }
    }
    /* Skylake / Comet Lake fallback: OFFCORE_REQUESTS_OUTSTANDING.ALL_DATA_RD (event=0x60,umask=0x08) */
    return 0x0860ULL;
}

static inline void kettle_sq_init_global_slow(void) {
    static int lock = 0;
    while (__atomic_test_and_set(&lock, __ATOMIC_ACQUIRE)) _mm_pause();
    if (__atomic_load_n(&g_kettle_sq.inited, __ATOMIC_RELAXED)) {
        __atomic_clear(&lock, __ATOMIC_RELEASE);
        return;
    }

    const char *en = getenv("KETTLE_SQ_PACER");
    g_kettle_sq.enabled = (en && atoi(en) != 0) ? 1 : 0;
    g_kettle_sq.debug   = (getenv("KETTLE_SQ_DEBUG") != NULL) ? 1 : 0;

    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, NULL) >= 7) {
        __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
        g_kettle_sq.has_waitpkg = ((ecx & (1u << 5)) != 0 && getenv("KETTLE_NO_WAITPKG") == NULL) ? 1 : 0;
    }

    const uint64_t hz = kettle_sq_detect_tsc_hz();
    g_kettle_sq.tsc_hz = hz;

    /* Hybrid Raptor Lake P-core PMU discovery (no hardcoding!) */
#if defined(__linux__)
    uint32_t core_type = kettle_sq_read_sysfs_u32("/sys/bus/event_source/devices/cpu_core/type", UINT32_MAX);
    const int is_hybrid = (core_type != UINT32_MAX);
    g_kettle_sq.pmu_type      = is_hybrid ? core_type : (uint32_t)PERF_TYPE_RAW;
#else
    const int is_hybrid = 0;
    g_kettle_sq.pmu_type = 0;
#endif
    g_kettle_sq.sq_raw_config = kettle_sq_detect_raw_cfg(is_hybrid);

    int workers = 0;
    const char *ws = getenv("KETTLE_IMC_WORKERS");
    if (ws) workers = atoi(ws);
#if defined(__linux__)
    if (workers <= 0) {
        cpu_set_t cs; CPU_ZERO(&cs);
        if (sched_getaffinity(0, sizeof(cs), &cs) == 0) {
            int c = CPU_COUNT(&cs);
            if (c > 1) workers = c;
        }
        if (workers <= 0) {
            CPU_ZERO(&cs);
            if (sched_getaffinity(getpid(), sizeof(cs), &cs) == 0) {
                int c = CPU_COUNT(&cs);
                if (c > 1) workers = (c > 5) ? 5 : c;
            }
        }
    }
#endif
    if (workers <= 0) workers = 3;
    g_kettle_sq.workers = workers;

    const char *bdp_s  = getenv("KETTLE_SQ_BDP_LINES");
    const char *mult_s = getenv("KETTLE_SQ_BDP_MULT");
    double bdp_lines   = bdp_s  ? atof(bdp_s)  : 47.4;  /* raptorlake-ddr4 DDR4-3200: 37.92GB/s * 80ns / 64B */
    double bdp_mult    = mult_s ? atof(mult_s) : 1.15;  /* <= 1.15x BDP = 54.5 total lines */
    double q_tgt       = (bdp_lines * bdp_mult) / (double)workers;
    if (q_tgt < 4.0)  q_tgt = 4.0;
    if (q_tgt > 24.0) q_tgt = 24.0;
    if (!is_hybrid && g_kettle_sq.sq_raw_config == 0x0860ULL && !bdp_s && q_tgt > 9.5) {
        q_tgt = 9.5;
    }
    g_kettle_sq.q_target_per_core = q_tgt;

    /* Retention clamp: default max_oh = 8.0% GEMV pause -> >=92% tok/s retention.
       Set KETTLE_SQ_MAX_OVERHEAD_PCT=18 to let zero-root MSR=0 pull SQ all the way to <=13.6/core. */
    const char *oh_s = getenv("KETTLE_SQ_MAX_OVERHEAD_PCT");
    double max_oh = oh_s ? atof(oh_s) : 8.0;
    if (max_oh < 0.0)  max_oh = 0.0;
    if (max_oh > 50.0) max_oh = 50.0;
    const double solo_worker_bps = (36.5e9) / (double)workers; /* ~9.125 GB/s/core on 4P */
    const double active_4k_tsc   = (4096.0 * (double)hz) / solo_worker_bps;
    g_kettle_sq.max_delay_4kib_tsc = (uint64_t)((max_oh / (100.0 - max_oh)) * active_4k_tsc);
    g_kettle_sq.min_tpause_tsc     = (hz * (g_kettle_sq.has_waitpkg ? 35ULL : 180ULL)) / 1000000000ULL;

    /* Critically damped PI gains scaled to TSC Hz (at 3 GHz: kp=18, ki=6 ticks/4KiB/line) */
    const double hz_scale = (double)hz / 3000000000.0;
    g_kettle_sq.kp_ticks_per_line = 18.0 * hz_scale;
    g_kettle_sq.ki_ticks_per_line =  6.0 * hz_scale;

    /* Graceful TSC rate-pacer fallback (default 34.0 GB/s -> ~92% retention) */
    const char *cap_s = getenv("KETTLE_IMC_MAX_GBPS");
    double cap_gbps   = cap_s ? atof(cap_s) : 34.0;
    if (cap_gbps > 0.0) {
        double w_bps = (cap_gbps * 1e9) / (double)workers;
        uint64_t c4k = (uint64_t)((4096.0 * (double)hz) / w_bps);
        g_kettle_sq.tsc_cycles_per_4kib  = c4k;
        g_kettle_sq.tsc_max_burst_cycles = c4k * 2ULL;
    }

    __atomic_store_n(&g_kettle_sq.inited, 1, __ATOMIC_RELEASE);
    __atomic_clear(&lock, __ATOMIC_RELEASE);
}

static inline void kettle_sq_pacer_ensure_init(void) {
    if (__builtin_expect(!__atomic_load_n(&g_kettle_sq.inited, __ATOMIC_ACQUIRE), 0)) {
        kettle_sq_init_global_slow();
    }
}

/* Lock-free Linux perf_event_mmap_page seqlock + RDPMC (~6-8 ns/counter on Raptor Cove) */
#if defined(__linux__)
static inline int kettle_sq_read_pmc(const struct perf_event_mmap_page *pc, uint64_t *out) {
    uint32_t seq, idx;
    uint16_t width;
    int64_t  offset;
    uint64_t pmc = 0;
    for (int tries = 0; tries < 8; ++tries) {
        seq = __atomic_load_n(&pc->lock, __ATOMIC_ACQUIRE);
        if (__builtin_expect(seq & 1u, 0)) { _mm_pause(); continue; }
        __asm__ __volatile__("" ::: "memory");
        if (__builtin_expect(!pc->cap_user_rdpmc, 0)) return 0;
        idx    = __atomic_load_n(&pc->index,     __ATOMIC_RELAXED);
        if (__builtin_expect(idx == 0u, 0)) return 0; /* unscheduled or migrated to E-core */
        offset = __atomic_load_n(&pc->offset,    __ATOMIC_RELAXED);
        width  = __atomic_load_n(&pc->pmc_width, __ATOMIC_RELAXED);
        if (__builtin_expect(width == 0u || width >= 64u, 0)) continue;
        uint32_t lo, hi;
        __asm__ __volatile__("rdpmc" : "=a"(lo), "=d"(hi) : "c"(idx - 1u) : "memory");
        pmc = ((uint64_t)hi << 32) | (uint64_t)lo;
        const unsigned shift = 64u - (unsigned)width;
        pmc = (uint64_t)((int64_t)(pmc << shift) >> shift); /* 48-bit sign-extend */
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__builtin_expect(__atomic_load_n(&pc->lock, __ATOMIC_RELAXED) == seq, 1)) {
            *out = (uint64_t)(offset + (int64_t)pmc);
            return 1;
        }
    }
    return 0;
}

static inline int kettle_sq_open_perf(uint32_t pmu_type, uint64_t raw_cfg, int group_fd, int disabled) {
    struct perf_event_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.type           = pmu_type;
    attr.size           = sizeof(attr);
    attr.config         = raw_cfg;
    attr.disabled       = disabled ? 1u : 0u;
    attr.exclude_kernel = 1u; /* REQUIRED for unprivileged perf_event_paranoid == 2 */
    attr.exclude_hv     = 1u;
    return (int)syscall(SYS_perf_event_open, &attr, (pid_t)0, -1, group_fd, PERF_FLAG_FD_CLOEXEC);
}
#else
static inline int kettle_sq_read_pmc(const struct perf_event_mmap_page *pc, uint64_t *out) {
    (void)pc; (void)out;
    return 0;
}
#endif

static inline void kettle_sq_init_tls_slow(void) {
    kettle_sq_pacer_ensure_init();
    struct kettle_sq_tls *t = &tls_kettle_sq;
    if (!g_kettle_sq.enabled) {
        t->mode = KETTLE_SQ_DISABLED;
        return;
    }

    (void)pthread_once(&g_kettle_sq_key_once, kettle_sq_make_key);
    t->pgsz   = (size_t)sysconf(_SC_PAGESIZE);
    t->fd_cyc = -1;
    t->fd_sq  = -1;

#if defined(__linux__)
    /* Force fallback if requested for A/B testing */
    const int force_tsc = (getenv("KETTLE_SQ_FORCE_TSC") != NULL);
    if (!force_tsc) {
        /* Leader: CPU_CLK_UNHALTED.THREAD (0x003C -> Fixed Counter 1 on cpu_core) */
        int fd_cyc = kettle_sq_open_perf(g_kettle_sq.pmu_type, 0x003CULL, -1, 1);
        /* Follower: OFFCORE_REQUESTS_OUTSTANDING.DATA_RD (0x0820 on Raptor Cove) */
        int fd_sq  = (fd_cyc >= 0) ? kettle_sq_open_perf(g_kettle_sq.pmu_type, g_kettle_sq.sq_raw_config, fd_cyc, 0) : -1;

        if (fd_cyc >= 0 && fd_sq >= 0) {
            void *m_cyc = mmap(NULL, t->pgsz, PROT_READ, MAP_SHARED, fd_cyc, 0);
            void *m_sq  = mmap(NULL, t->pgsz, PROT_READ, MAP_SHARED, fd_sq,  0);
            if (m_cyc != MAP_FAILED && m_sq != MAP_FAILED) {
                t->fd_cyc = fd_cyc; fd_cyc = -1;
                t->fd_sq  = fd_sq;  fd_sq  = -1;
                t->pc_cyc = (struct perf_event_mmap_page *)m_cyc;
                t->pc_sq  = (struct perf_event_mmap_page *)m_sq;
                (void)ioctl(t->fd_cyc, PERF_EVENT_IOC_RESET,  PERF_IOC_FLAG_GROUP);
                (void)ioctl(t->fd_cyc, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);

                uint64_t c0 = 0, q0 = 0;
                if (kettle_sq_read_pmc(t->pc_cyc, &c0) && kettle_sq_read_pmc(t->pc_sq, &q0)) {
                    t->prev_cyc = c0;
                    t->prev_sq  = q0;
                    t->has_prev = 1;
                    t->q_ema    = g_kettle_sq.q_target_per_core;
                    t->mode     = KETTLE_SQ_RDPMC_PI;
                    (void)pthread_setspecific(g_kettle_sq_key, t);
                    if (g_kettle_sq.debug) {
                        fprintf(stderr, "[kettle_sq] mode=rdpmc pmu=%u cfg=0x%lx tgt=%.2f/core max_delay=%lu tsc\n",
                                g_kettle_sq.pmu_type, (unsigned long)g_kettle_sq.sq_raw_config,
                                g_kettle_sq.q_target_per_core, (unsigned long)g_kettle_sq.max_delay_4kib_tsc);
                    }
                    return;
                }
            } else {
                if (m_cyc != MAP_FAILED) munmap(m_cyc, t->pgsz);
                if (m_sq  != MAP_FAILED) munmap(m_sq,  t->pgsz);
            }
        }
        /* Clean up partial open on failure (e.g., perf_event_paranoid >= 3 / EACCES / E-core) */
        kettle_sq_tls_destroy(t);
        if (fd_sq  >= 0) close(fd_sq);
        if (fd_cyc >= 0) close(fd_cyc);
    }
#endif

    t->mode = KETTLE_SQ_TSC_FALLBACK;
    if (g_kettle_sq.debug) {
        fprintf(stderr, "[kettle_sq] mode=tsc_fallback (errno=%d) cap_4k_tsc=%lu\n",
                errno, (unsigned long)g_kettle_sq.tsc_cycles_per_4kib);
    }
}

#if defined(__WAITPKG__) || (defined(__GNUC__) && __GNUC__ >= 10) || (defined(__clang__) && __clang_major__ >= 11)
__attribute__((target("waitpkg")))
static inline void kettle_sq_tpause_c01(uint64_t target_tsc) {
    while (__rdtsc() < target_tsc) {
        _tpause(1, target_tsc); /* C0.1: drains LFB/SQ with ~15-25 ns exit latency */
    }
}
#endif

static inline uint64_t kettle_sq_drain_wait(uint64_t wait_tsc) {
    _mm_lfence();
    const uint64_t target = __rdtsc() + wait_tsc;
#if defined(__WAITPKG__) || (defined(__GNUC__) && __GNUC__ >= 10) || (defined(__clang__) && __clang_major__ >= 11)
    if (g_kettle_sq.has_waitpkg) {
        kettle_sq_tpause_c01(target);
        const uint64_t end = __rdtsc();
        return (end > target) ? (end - target) : 0ULL;
    }
#endif
    while (__rdtsc() < target) _mm_pause();
    const uint64_t end = __rdtsc();
    return (end > target) ? (end - target) : 0ULL;
}

static inline void kettle_sq_tsc_fallback_pace(struct kettle_sq_tls *t, uint64_t chunks_4k) {
    const uint64_t c4k = g_kettle_sq.tsc_cycles_per_4kib;
    if (c4k == 0) return;
    const uint64_t now = __rdtsc();
    if (t->tsc_next == 0 || now > t->tsc_next + g_kettle_sq.tsc_max_burst_cycles) {
        t->tsc_next = now;
    }
    t->tsc_next += chunks_4k * c4k;
    if (t->tsc_next > now + g_kettle_sq.min_tpause_tsc) {
        kettle_sq_drain_wait(t->tsc_next - now);
    }
}

/* Call right after a GPU Quiet Gate _umwait pause so the paused window does not skew PI state */
static inline void kettle_sq_pacer_resync(void) {
    struct kettle_sq_tls *t = &tls_kettle_sq;
    t->tsc_next = 0;
    t->accum_delay_tsc = 0;
    t->overshoot_tsc = 0;
    if (t->mode == KETTLE_SQ_RDPMC_PI) {
        uint64_t c = 0, q = 0;
        if (kettle_sq_read_pmc(t->pc_cyc, &c) && kettle_sq_read_pmc(t->pc_sq, &q)) {
            t->prev_cyc = c; t->prev_sq = q; t->has_prev = 1;
        } else {
            t->has_prev = 0;
        }
    }
}

/* Hot-path entry point: 1 add + predictable branch on non-boundary blocks; paces at 4KiB, samples rdpmc at 16KiB */
static inline void kettle_sq_pacer_tick(size_t bytes_streamed) {
    struct kettle_sq_tls *t = &tls_kettle_sq;
    if (__builtin_expect(t->mode == KETTLE_SQ_UNINIT, 0)) {
        kettle_sq_init_tls_slow();
    }
    if (__builtin_expect(t->mode == KETTLE_SQ_DISABLED, 0)) return;

    t->accum_bytes += bytes_streamed;
    if (__builtin_expect(t->accum_bytes < 4096u, 1)) return;

    const uint64_t chunks_4k = (uint64_t)(t->accum_bytes >> 12);
    t->accum_bytes &= 4095u;

    if (__builtin_expect(t->mode == KETTLE_SQ_TSC_FALLBACK, 0)) {
        kettle_sq_tsc_fallback_pace(t, chunks_4k);
        return;
    }

    /* 1. Outer closed-loop rdpmc PI update every 16 KiB (~1.8 us -> <0.9% overhead) */
    t->sample_bytes += (size_t)(chunks_4k << 12);
    if (t->sample_bytes >= 16384u) {
        t->sample_bytes = 0;
        uint64_t cur_cyc = 0, cur_sq = 0;
        if (__builtin_expect(kettle_sq_read_pmc(t->pc_cyc, &cur_cyc) &&
                             kettle_sq_read_pmc(t->pc_sq,  &cur_sq), 1)) {
            if (t->has_prev) {
                const uint64_t d_cyc = cur_cyc - t->prev_cyc;
                const uint64_t d_sq  = cur_sq  - t->prev_sq;
                /* Reject noisy short windows (<2000 cyc) or preempt/barrier/gate jumps (>2M cyc) */
                if (d_cyc >= 2000ULL && d_cyc <= 2000000ULL) {
                    const double q_inst = (double)d_sq / (double)d_cyc;
                    t->q_ema = 0.5 * q_inst + 0.5 * t->q_ema;

                    double err = t->q_ema - g_kettle_sq.q_target_per_core;
                    if (err > -0.5 && err < 0.3) err = 0.0; /* deadband prevents limit-cycle jitter */

                    const double max_d = (double)g_kettle_sq.max_delay_4kib_tsc;
                    t->integ_ticks += g_kettle_sq.ki_ticks_per_line * err;
                    if (t->integ_ticks < 0.0)   t->integ_ticks = 0.0;
                    if (t->integ_ticks > max_d) t->integ_ticks = max_d;

                    double u = t->integ_ticks + g_kettle_sq.kp_ticks_per_line * err;
                    if (u < 0.0)   u = 0.0;
                    if (u > max_d) u = max_d;
                    t->delay_per_4kib_tsc = (uint64_t)u;
                }
            }
            t->prev_cyc = cur_cyc;
            t->prev_sq  = cur_sq;
            t->has_prev = 1;
        } else {
            /* Counter temporarily unscheduled (e.g., E-core migration): apply TSC fallback for this tick */
            t->has_prev = 0;
            kettle_sq_tsc_fallback_pace(t, chunks_4k);
            return;
        }
    }

    /* 2. Inner 4 KiB pacing drain (accumulates sub-35ns delays to avoid _tpause fixed-overhead waste) */
    if (t->delay_per_4kib_tsc > 0) {
        uint64_t add_d = chunks_4k * t->delay_per_4kib_tsc;
        if (t->overshoot_tsc > 0) {
            if (t->overshoot_tsc >= add_d) { t->overshoot_tsc -= add_d; add_d = 0; }
            else { add_d -= t->overshoot_tsc; t->overshoot_tsc = 0; }
        }
        t->accum_delay_tsc += add_d;
        if (t->accum_delay_tsc >= g_kettle_sq.min_tpause_tsc) {
            const uint64_t w = t->accum_delay_tsc;
            t->accum_delay_tsc = 0;
            t->overshoot_tsc = kettle_sq_drain_wait(w);
        }
    }
}

#else
static inline void kettle_sq_pacer_ensure_init(void) {}
static inline void kettle_sq_pacer_resync(void) {}
static inline void kettle_sq_pacer_tick(size_t b) { (void)b; }
#endif
#endif /* KETTLE_SQ_PACER_H */
