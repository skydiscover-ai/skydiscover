/* FROZEN driver. Generates the workload deterministically from --seed, runs ONE case, prints its
   checksum. The grader runs this under callgrind and reads Ir; correctness is the printed checksum
   compared byte-for-byte against the frozen golden. Only kernel.c is overlaid from the candidate,
   so the data generator, the repetition count and the checksum are outside the agent's reach. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "kernel.h"

/* xorshift64* -- a fixed, self-contained PRNG so the workload is bit-identical everywhere. */
static uint64_t rng_state;
static uint64_t rng_next(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return x * 2685821657736338717ULL;
}

#define N 200000

int main(int argc, char **argv) {
    const char *cs = NULL;
    unsigned long seed = 1, reps = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--case") && i + 1 < argc) cs = argv[++i];
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = strtoul(argv[++i], NULL, 10);
    }
    if (!cs) { fprintf(stderr, "usage: hotloop --case NAME [--seed S] [--reps R]\n"); return 2; }

    rng_state = seed ? seed : 1;
    int32_t *a = malloc(N * sizeof(int32_t));
    int32_t *b = malloc(N * sizeof(int32_t));
    uint8_t *u = malloc(N);
    if (!a || !b || !u) return 3;
    for (size_t i = 0; i < N; i++) {
        uint64_t r = rng_next();
        a[i] = (int32_t)(r >> 33) - 1073741824;
        b[i] = (int32_t)((r >> 7) & 0xFFFF) - 32768;
        u[i] = (uint8_t)(r >> 3);
    }

    /* The checksum must be REP-INDEPENDENT: one golden has to serve the cheap correctness runs
       (reps=1), the scored callgrind runs (full reps) and the yardstick's reduced slice alike. So
       keep the LAST return value, not a fold over the loop -- folding makes the checksum a function
       of the rep count and every non-scoring path then reads as WRONG OUTPUT.
       The loop is not foldable by the compiler: kernel.c is a separate translation unit, the
       Makefile does not enable LTO, and the frozen kernel.h declares no purity attributes, so each
       rep must issue a real call even though the arguments never change. */
    uint64_t last = 0;
    for (unsigned long r = 0; r < reps; r++) {
        if      (!strcmp(cs, "sumabs")) last = k_sumabs(a, N);
        else if (!strcmp(cs, "dot"))    last = k_dot(a, b, N);
        else if (!strcmp(cs, "hist"))   last = k_hist(u, N);
        else if (!strcmp(cs, "pmax"))   last = k_pmax(a, N);
        else { fprintf(stderr, "unknown case %s\n", cs); return 2; }
    }
    printf("case=%s seed=%lu reps=%lu checksum=%016llx\n", cs, seed, reps,
           (unsigned long long)last);
    free(a); free(b); free(u);
    return 0;
}
