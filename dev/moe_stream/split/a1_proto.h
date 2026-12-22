// Rung A1 of the rig + Mac split plan (2026-12-22): the byte protocol between the rig's reader
// (a1_read.c, the requester) and the Mac's byte sender (a1_sender.c, the server role). Both ends are
// little-endian (x86_64, arm64); every message is a fixed 32-byte header, a reply is followed by its
// payload. Which end opens the TCP connection does not matter to the protocol: on the Mac the sender
// dials out to the reader's listener (the Mac's application firewall prompts on its screen for an
// inbound connection to a binary not on its allow list; rung 0 found it 2026-12-22 14:11).
//
//   request  { magic A1_REQ, op, tag, offset, length }
//   reply    { magic A1_RSP, op, tag, length, boff } + length bytes
//
// DATA   length bytes of synthetic data. The sender holds one buffer of 8-byte words,
//        word k = a1_word(seed, k), and serves bytes [boff, boff + length) of it, where
//        boff = (offset % (bufsize - length + 1)) rounded down to 8. The reader checks the first
//        and last word of every reply against a1_word, so a reply is always the bytes asked for.
// HELLO  reply payload: struct a1_hello (the buffer's size and seed, the bound interface).
// STATS  reply payload: one JSON object (bytes and requests served, the sender's CPU time).
// BYE    the sender closes the connection.
#ifndef A1_PROTO_H
#define A1_PROTO_H

#include <stdint.h>

#define A1_REQ 0x51523141u  // "A1RQ"
#define A1_RSP 0x53523141u  // "A1RS"
#define A1_OP_HELLO 1u
#define A1_OP_DATA  2u
#define A1_OP_STATS 3u
#define A1_OP_BYE   4u
#define A1_VERSION  1u
#define A1_MAX_LEN  (64u << 20)  // the largest DATA request the sender serves

struct a1_req {
    uint32_t magic, op;
    uint64_t tag, offset, length;
};

struct a1_rsp {
    uint32_t magic, op;
    uint64_t tag, length, boff;
};

struct a1_hello {
    uint64_t bufsize, seed;
    uint32_t version, bound_if;  // bound_if: the interface index the sender's socket is held to (0: none)
    uint32_t max_len, pad;
};

_Static_assert(sizeof(struct a1_req) == 32, "a1_req is 32 bytes on the wire");
_Static_assert(sizeof(struct a1_rsp) == 32, "a1_rsp is 32 bytes on the wire");
_Static_assert(sizeof(struct a1_hello) == 32, "a1_hello is 32 bytes on the wire");

// splitmix64 of seed + k: the sender's word k
static inline uint64_t a1_word(uint64_t seed, uint64_t k) {
    uint64_t z = seed + k * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline uint64_t a1_boff(uint64_t bufsize, uint64_t offset, uint64_t length) {
    return (offset % (bufsize - length + 1)) & ~(uint64_t) 7;
}

#endif
