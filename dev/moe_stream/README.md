# MoE expert streaming: experiment notes

The question (operator, 2026-10-14) is whether this machine can run MoE models far larger than VRAM plus RAM by streaming routed experts from NVMe. The approach is llama.cpp PR #25294 (`--moe-stream`, `--moe-stream-cache`, `--moe-stream-io-threads`, `--moe-stream-direct`). The PR is unmerged and not in llama-cpp-python.

The target is a ~1T-A40B model at Q4, about 600 GB, on the 4 TB drive. A second question is whether splitting the reads across both drives (RAID0) speeds the stream.

Plan:
1. Drive read ceilings (this file).
2. The PR branch built standalone: `llama-bench` / `llama-server`, layer split over the two 3090s, explicit cache size, `--moe-stream-io-threads` tuned first.
3. Only if step 2 is interesting: a throwaway LLMVP branch, not a port.

## Step 1: drive read ceilings (`diskbench.py`, 2026-10-14)

`diskbench.py` models the PR's I/O pool, since fio is not installed:
- N threads each issue O_DIRECT `pread`s at random 4 KiB-aligned offsets.
- The test file is 32 GiB of written random data per drive. Trimmed blocks would read back without touching NAND.
- Every cell ran for 5 s.
- Raw rows are in `results/diskbench_20261014_124808.json`.

Drives: two WD SN850X, both PCIe 4.0 x4.
- `nvme0`: 4 TB data drive, on CPU lanes (root port 00:06.0).
- `nvme1`: 2 TB boot drive, behind the chipset (root port 00:1a.0, DMI 4.0 x8).

Read GB/s by block size and thread count, per drive (the two drives agree within 1 %):

| block | 1 thread | 2 | 4 | 8 | 16–32 |
|---|---|---|---|---|---|
| 256 KiB | 2.2 | 3.4–3.7 | 5.9–6.1 | 6.9 | 6.9 |
| 1 MiB | 4.4–4.6 | 6.7–6.8 | 6.9 | 6.9 | 6.9 |
| 4 MiB | 6.1 | 6.8–6.9 | 6.9 | 6.9 | 6.9 |
| 16–32 MiB | 6.7–6.8 | 6.9 | 6.9 | 6.9 | 6.9 |

Both drives read at once: **13.6–13.8 GB/s** (6.8–6.9 + 6.8–6.9) at every block size and every thread count tested. Neither the chipset link nor the CPU limits the pair; two drives read twice as fast as one.

What this means:
- **One drive is a flat 6.9 GB/s ceiling for expert slabs.** A Q4 expert of a ~1T MoE is about 8–25 MB. Reads that size saturate a drive with 2 threads. 256 KiB pieces need 8.
- **Striping across both drives doubles it to ~13.8 GB/s,** with no shared-link penalty. For the PR this needs block-level striping (md RAID0). A split GGUF on two drives does not help, because layers are read in order and only one drive would be busy at a time.
- **Rough per-token cost** (an estimate, to check in step 2). Take ~25B routed parameters active per token at Q4, about 14 GB of expert weights per token. With a cache hit rate h, the I/O floor is:
  - one drive: ~2(1−h) s per token;
  - striped: ~(1−h) s per token.
  
  At h = 0.75 (the PR author's GLM-5.2 runs) that is a ~2 vs ~4 tokens/s ceiling from I/O alone, before compute.
- **Space for RAID0.** md RAID0 accepts members of unequal size, but only the common size is striped. A ~600 GB model striped needs ~300 GB on each drive. The boot drive has ~128 GB free in `/home`. A 1 TB partition (`nvme1n1p3`) is not mounted in Linux and looks like a Windows install; using it is the operator's decision.

Test files (64 GiB total) were left in place for re-runs:
- `/mnt/rockolmo/moe_stream_bench/read_test.bin`
- `~/moe_stream_bench/read_test.bin`
