/* FROZEN. The kernel ABI the grader's driver calls. Do not edit -- the overlay only takes kernel.c. */
#ifndef HOTLOOP_KERNEL_H
#define HOTLOOP_KERNEL_H
#include <stddef.h>
#include <stdint.h>

/* Every kernel returns a 64-bit checksum of its own result, so correctness is a byte-exact
   comparison against the frozen golden regardless of HOW the result was computed. */
uint64_t k_sumabs(const int32_t *x, size_t n);
uint64_t k_dot(const int32_t *a, const int32_t *b, size_t n);
uint64_t k_hist(const uint8_t *x, size_t n);
uint64_t k_pmax(const int32_t *x, size_t n);

#endif
