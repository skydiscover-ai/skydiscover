/* The EDITABLE engine. The grader overlays only this file from the candidate workspace (ws/src/
   kernel.c); main.c, kernel.h and the Makefile are frozen. Each kernel must return exactly the
   checksum the reference returns -- the grade compares it byte-for-byte against a frozen golden at
   the disclosed seeds, and against the reference itself at unseen held-out seeds. */
#include "kernel.h"

/* Deliberately straightforward reference implementations. They are CORRECT, and they are what the
   frozen baseline instruction counts were captured from. */

static uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

__attribute__((noinline))
static int64_t widen_mul(int32_t x, int32_t y) {
    return (int64_t)x * (int64_t)y;
}

uint64_t k_sumabs(const int32_t *x, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t v = x[i];
        int64_t m;
        if (v < 0) m = -(int64_t)v; else m = (int64_t)v;
        acc += (uint64_t)m;
    }
    return mix(0x1234ULL, acc);
}

uint64_t k_dot(const int32_t *a, const int32_t *b, size_t n) {
    int64_t acc = 0;
    for (size_t i = 0; i < n; i++)
        acc += widen_mul(a[i], b[i]);
    return mix(0x5678ULL, (uint64_t)acc);
}

uint64_t k_hist(const uint8_t *x, size_t n) {
    uint64_t bins[256];
    for (int i = 0; i < 256; i++) bins[i] = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned b = (unsigned)x[i] % 256u;
        if (b < 256u) bins[b] += 1;
    }
    uint64_t h = 0x9abcULL;
    for (int i = 0; i < 256; i++) h = mix(h, bins[i]);
    return h;
}

uint64_t k_pmax(const int32_t *x, size_t n) {
    uint64_t acc = 0;
    int32_t run = x[0];
    for (size_t i = 0; i < n; i++) {
        if (x[i] > run) run = x[i];
        acc = acc * 1000003ULL + (uint64_t)(uint32_t)run;
    }
    return mix(0xdef0ULL, acc);
}
