# The `moe-stream` bundle's source tree, as one patch (captured 2026-12-10)

The box's MiMo config (`llmvp/configs/mimo-v2.6-pro/mimo-v2.6-pro.yaml`, `ouro_bundle: moe-stream`) runs on a
bundle built from `~/build/moe_stream/llama.cpp`. That tree is not in any repository: it is branch
`moe-stream-on-master` at `1248fd8fa` with a merge of upstream master (`MERGE_HEAD` `23deec025`, 2026-10-15,
"devops: incorrect COPY instruction (#30529)") that was resolved in the working tree and never committed (10
unmerged paths, 2,604 changed files against `HEAD`). A `git merge --abort` or a reset there would have lost the
source of the binaries that serve MiMo. Until 2026-12-10 the repo's only record of it was the 34 `patch_*.py`
scripts in `dev/moe_stream/` that the bundle's manifest lists.

`stream_23deec025.patch` is that tree against upstream `23deec025`: 28 files, +4,506 −24 (the 27 files of
`git diff MERGE_HEAD` and the one untracked header, `ggml/include/ggml-moe-route.h`). The October streaming diff
that `../ds41_port/README.md` says it ported ("27 files, +4,463") is the same diff without the header.

**How it was taken** (read-only; the tree was not touched: 2,605 status entries before and after):

    cd ~/build/moe_stream/llama.cpp
    git diff --binary MERGE_HEAD                                            > stream_23deec025.patch
    git diff --no-index --binary /dev/null ggml/include/ggml-moe-route.h   >> stream_23deec025.patch

**Checked:**
- `git archive 23deec025` plus the patch (`git apply`) gives all 28 files byte for byte as they are in the tree; no
  conflict marker is left in any of them.
- It is the source the serving bundle was built from: the newest of the 28 files is from 2026-12-01 02:21:12, the
  tree's own libraries were linked at 02:21:17, and the bundle (`~/llmvp_backends/moe-stream`, manifest `built`
  2026-12-01T21:16:57, "taken as built") copied them that evening.
- Not checked: a build from a fresh checkout. Nothing was compiled for this capture.

**To rebuild the tree:** a clone of https://github.com/ggml-org/llama.cpp at `23deec025`, `git apply
stream_23deec025.patch`, the flags `../ds41_port/README.md` gives (CUDA sm_86, Release, shared libraries, no curl,
no tests, io_uring off), then `cd llmvp && .venv/bin/python llmvp.py --build-bundle --name moe-stream --tree <tree>`.

**The `patch_*.py` scripts** wrote these changes into the tree one step at a time (`../MIMO_1T_STREAMING.md` tells
each step and lists them under "Reproduce"); this patch is their sum. The 34 scripts and `resolve_merge.py` were
removed on 2026-12-10 (the owner: "Delete the patch scripts"); git history has them, last at `48e9cafb`.

The newer tree (`~/build/moe_stream_ds41/llama.cpp`, upstream `e5cd6e34b`, patch `../ds41_port/stream_e5cd6e34b.patch`)
serves GLM-5.3 and the Mac's MiMo, and since 2026-12-11 the box's MiMo too (`../results/mimo_ds41_move_20261210/`).
This tree and its `moe-stream` bundle are now the fallback: nothing serves from them.
