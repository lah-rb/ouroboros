#!/usr/bin/env python3
"""Send a split tensor's parts to all GPUs at once. 2026-11-28, step 13 in README.md.

Under tensor split (-sm tensor) every expert slab is cut across the two GPUs, and the loader uploads it with one
ggml_backend_tensor_set. The meta buffer's set_tensor walks the devices in turn, and each device's copy is a
cudaMemcpy on that device's per-thread stream followed by a synchronize: the slab's first half goes to GPU 0, the
call waits, then the second half goes to GPU 1. The two PCIe links never carry the same upload together.

With GGML_META_PARALLEL_SET=1 the calling thread makes the first device's copies while one helper thread per
further device makes that device's; set_tensor returns when all are done, as before. The helpers are kept per
calling thread (the loader's I/O workers each get their own), so an upload costs two condition-variable handoffs,
not a thread start. Sets under 256 KiB stay on the calling thread.

The bytes written and where they land are the same; only the order in time changes. Unset or 0 keeps the function
as it was. It applies to every split tensor's set, so the model's own load is covered too. Idempotent.

    python dev/moe_stream/patch_parallel_upload.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

G = "ggml/src/ggml-backend-meta.cpp"
MARK = "GGML_META_PARALLEL_SET"
FN = "static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {\n"
NEXT = "static void ggml_backend_meta_buffer_get_tensor("

INCLUDES_OLD = "#include <cmath>\n#include <cstddef>\n#include <cstdint>\n#include <cstring>\n#include <map>\n#include <memory>\n"
INCLUDES_NEW = ("#include <cmath>\n#include <condition_variable>\n#include <cstddef>\n#include <cstdint>\n#include <cstdlib>\n#include <cstring>\n"
                "#include <functional>\n#include <map>\n#include <memory>\n#include <mutex>\n#include <thread>\n")

HELPERS = """// GGML_META_PARALLEL_SET=1: a split tensor's set_tensor sends every device its part at the same time. Each device's
// copy is a synchronous copy on that device's own per-thread stream, so without this a tensor split over two GPUs
// goes to one, then to the other. The calling thread makes the first device's copies and one helper thread per
// further device makes that device's; the set returns when all are done, as before.
struct ggml_backend_meta_set_call {
    ggml_tensor * tensor;
    const void  * data;
    size_t offset, size, n_copies, stride_tensor, stride_data;
};

struct ggml_backend_meta_set_helper {
    std::mutex              mtx;
    std::condition_variable cv;
    std::function<void()>   job;
    bool has_job = false;
    bool done    = true;
    bool stop    = false;
    std::thread th;

    ggml_backend_meta_set_helper() {
        th = std::thread([this]() {
            std::unique_lock<std::mutex> lk(mtx);
            while (true) {
                cv.wait(lk, [this]() { return has_job || stop; });
                if (!has_job) {
                    break; // stopping
                }
                std::function<void()> j = std::move(job);
                has_job = false;
                lk.unlock();
                j();
                lk.lock();
                done = true;
                cv.notify_all();
            }
        });
    }

    ~ggml_backend_meta_set_helper() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv.notify_all();
        th.join();
    }

    void run(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            job     = std::move(f);
            has_job = true;
            done    = false;
        }
        cv.notify_all();
    }

    void wait() {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [this]() { return done; });
    }
};

static bool ggml_backend_meta_parallel_set() {
    static const bool on = []() {
        const char * s = std::getenv("GGML_META_PARALLEL_SET");
        return s != nullptr && std::atoi(s) != 0;
    }();
    return on;
}

// calls[j] = device j's copies. Device 0's on this thread, the others' on this thread's helpers, all at once
static void ggml_backend_meta_run_set_calls(const std::vector<std::vector<ggml_backend_meta_set_call>> & calls) {
    static thread_local std::vector<std::unique_ptr<ggml_backend_meta_set_helper>> helpers;
    auto run = [](const std::vector<ggml_backend_meta_set_call> & cs) {
        for (const auto & c : cs) {
            ggml_backend_tensor_set_2d(c.tensor, c.data, c.offset, c.size, c.n_copies, c.stride_tensor, c.stride_data);
        }
    };
    while (helpers.size() + 1 < calls.size()) {
        helpers.emplace_back(new ggml_backend_meta_set_helper());
    }
    for (size_t j = 1; j < calls.size(); j++) {
        if (!calls[j].empty()) {
            helpers[j - 1]->run([&calls, &run, j]() { run(calls[j]); });
        }
    }
    if (!calls.empty()) {
        run(calls[0]);
    }
    for (size_t j = 1; j < calls.size(); j++) {
        if (!calls[j].empty()) {
            helpers[j - 1]->wait();
        }
    }
}

"""

HEAD_OLD = """    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

"""
HEAD_NEW = """    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    // set_2d: device j's copy, now or (GGML_META_PARALLEL_SET) together with the other devices' at set_flush
    const bool parallel_set = n_bufs > 1 && size >= 256*1024 && ggml_backend_meta_parallel_set();
    std::vector<std::vector<ggml_backend_meta_set_call>> set_calls(parallel_set ? n_bufs : 0);
    auto set_2d = [&](size_t j, ggml_tensor * t, const void * d, size_t o, size_t sz, size_t n, size_t st, size_t sd) {
        if (parallel_set) {
            set_calls[j].push_back({ t, d, o, sz, n, st, sd });
        } else {
            ggml_backend_tensor_set_2d(t, d, o, sz, n, st, sd);
        }
    };
    auto set_flush = [&]() {
        if (parallel_set) {
            ggml_backend_meta_run_set_calls(set_calls);
        }
    };

"""

BODY = [  # inside the function only
    ("ggml_backend_tensor_set_2d(simple_tensor,", "set_2d(j, simple_tensor,", 3),
    ("            GGML_ASSERT(offset_data*row_count == size);\n            return;\n", "            set_flush();\n            GGML_ASSERT(offset_data*row_count == size);\n            return;\n", 1),
    ("        GGML_ASSERT(offset_data*row_count == size);\n        return;\n", "        set_flush();\n        GGML_ASSERT(offset_data*row_count == size);\n        return;\n", 1),
    ("            GGML_ASSERT(offset_j == chunk_size_full);\n        } break;\n", "            set_flush();\n            GGML_ASSERT(offset_j == chunk_size_full);\n        } break;\n", 1),
]


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    text = (root / G).read_text()
    if MARK in text:
        print(f"already patched: {root}")
        return
    if text.count(INCLUDES_OLD) != 1 or text.count(FN) != 1 or text.count(NEXT) != 1:
        sys.exit(f"anchors not found exactly once in {G}")
    text = text.replace(INCLUDES_OLD, INCLUDES_NEW)
    start = text.index(FN)
    end = text.index(NEXT)
    body = text[start:end]
    if body.count(HEAD_OLD) != 1:
        sys.exit("the function's head is not as expected")
    body = body.replace(HEAD_OLD, HEAD_NEW)
    for old, new, n in BODY:
        if body.count(old) != n:
            sys.exit(f"expected {n} of this in set_tensor, found {body.count(old)}:\n{old}")
        body = body.replace(old, new)
    (root / G).write_text(text[:start] + HELPERS + body + text[end:])
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
