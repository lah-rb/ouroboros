# DFlash2 drafters under tensor split: design of the meta-backend fix (2026-12-20)

Status: design only. Nothing was built, patched or run on a GPU. Every claim about code cites the file and
line it was read from; line numbers are those of `/home/lah-rb/build/ouro_trees/fork-b11372` (commit
`cb7934c52`) unless a tree is named. What I could not settle from reading is in section 10.

Read first: `ROOT_CAUSE.md` beside this file.


## 0. The decision in brief

The fix is one new step in the meta backend: **gather, compute on one device, broadcast**.

When a node needs whole rows of a source whose rows are split across the devices, the meta backend

1. copies the other devices' slices of that source onto one device (the *gather device*) and joins them there
   with the device's own slice, bit for bit, in device order;
2. lets that one device compute the node with its normal kernel on the whole source;
3. copies the node's (small) result to the other devices, so the node is MIRRORED like any other.

It applies to every op the meta backend calls "per-row" (TOP_K, ARGSORT, ARGMAX, SUM_ROWS, CUMSUM, MEAN,
COUNT_EQUAL, the four norms, RMS_NORM_BACK, both cross-entropy ops) and to GET_ROWS from a table whose rows
are split. Those two cases are exactly the two nodes of the DFlash2 selector that cannot run today.

- One file changes: `ggml/src/ggml-backend-meta.cpp`. No model code, no CUDA code, no public header.
- A new standalone test: `tests/test-backend-meta-gather.cpp` (+ one line in `tests/CMakeLists.txt`).
- The change is inert for every graph that runs today: it only takes paths that abort now (section 4.7).
- It is **not** the literal "two-stage top-k" that ROOT_CAUSE.md named as fix 3. Section 3 gives the reasons
  and the numbers; the two-stage top-k is kept as a later optimisation with a measured trigger (section 11).


## 1. Five things found that change the brief

1. **`tests/test-backend-ops.cpp` does not mention the meta backend.** The match is `ggml_backend_metal_...`
   (the Metal backend). No test in fork-b11372 runs a ggml graph on the meta backend. The only test that
   uses it is `tests/test-llama-archs.cpp` (a "Meta" device over all non-CPU devices, :806-828), and it
   skips DFLASH (:746, :864). upstream-b13358 adds `tests/test-backend-allreduce.cpp`, a standalone
   test with `test` and `perf` modes for the reduction between devices: that file is the model for the new
   test (section 9.1).
2. **The existing PARTIAL to MIRRORED pipeline is lossy and must not carry logits.** The internal AllReduce
   converts every F32 tensor to BF16 for the wire (`ggml-cuda/allreduce.cu:433-435`,
   `GGML_CUDA_AR_BF16_THRESHOLD` default 1 byte); NCCL does the same from 32,768 elements
   (`ggml-cuda/ggml-cuda.cu:1014-1052`). A gather built as "pad each slice with zeros, then AllReduce" would
   round the logits to 8 bits of mantissa before the top-k. The design copies with
   `ggml_backend_tensor_copy_async` instead, which is `cudaMemcpyPeerAsync` on CUDA
   (`ggml-cuda/ggml-cuda.cu:2540-2591`): exact.
3. **`ggml_top_k` has no order.** The header says "the resulting top k indices are in no particular order"
   (`ggml/include/ggml.h:2463-2468`). The CPU kernel swaps its first two results to make the point
   (`ggml-cpu/ops.cpp:8811-8821`). The rig's build (nvcc 12.4, CCCL below 3.4.3) takes the full-argsort path
   (`ggml-cuda/top-k.cu:246-263`), so its output happens to be sorted by value; upstream-b13358 uses a radix
   select whose output order comes from `atomicAdd` and differs from run to run
   (`upstream-b13358/ggml/src/ggml-cuda/top-k.cu:340-377`). Consequences are in section 5.
4. **`/home` has 1.6 GB free** (`df`, 2026-12-20 23:xx: 718G, 100 %). A worktree (178 MB), its build (341 MB),
   a test build and a bundle (147 MB) do not belong there tonight. Section 8 puts them on `/mnt/rockolmo2`
   (1.7 TB free).
5. **LLMVP reads the drafter's whole logits to the host at every draft, and DFlash2 never uses them.**
   `speculative_dflash.py:737,740` adds every draft row as an output; llama.cpp then copies
   rows x 248,320 floats to the host (`src/llama-context.cpp:1938-1949`, `needs_raw_logits` :1695). That is
   4.97 MB a draft for one stream at block 4, on layer split too. Upstream's own loop adds DFlash2 rows with
   outputs off (`common/speculative.cpp:1268`). Not part of this fix; noted in section 11 because it is
   the same order of cost as the gather.


## 2. The graph, traced

### 2.1 Which tensors are split

The drafter file (81 tensors, read from the GGUF header) holds `fc`, the two norms, three selector tables
and five layers. Under `llama_meta_device_get_split_state` (`src/llama-model.cpp:379-884`):

| Tensor | Shape | State | Rule |
|---|---|---|---|
| `blk.N.attn_q/k/v.weight`, `ffn_up/gate.weight` | [5120, n] | AXIS_1 | :523, :573 |
| `blk.N.attn_output.weight`, `ffn_down.weight` | [n, 5120] | AXIS_0 | :541, :582 |
| `blk.N.attn_q_norm/k_norm.weight` [128] | 1-D | MIRRORED | :535 (`ne[1] == 1`) |
| `selector_hidden.weight` | [5120, 256] Q8_0 | MIRRORED | :606 "everything else" |
| `selector_predecessor.weight`, `selector_successor.weight` | [256, 248320] Q8_0 | MIRRORED | :606 |
| `blk.N.attn_conv_base`, `ffn_conv_base`, `*_conv_proj.weight`, `fc.weight`, norms | | MIRRORED | :606 |
| the TARGET's `output.weight`, borrowed (`dflash.cpp:803-813`) | [5120, 248320] Q5_K | AXIS_1, slices {V0, V1} | :593-597 |
| the TARGET's `token_embd.weight`, borrowed (`dflash.cpp:678-695`) | | MIRRORED | :606 |

The borrowed tensors live in the target's meta buffer, so their state comes from the target's callback
(`ggml-backend-meta.cpp:838-841` asks the device of the tensor's own buffer). The drafter's activations
are MIRRORED after each attention and FFN (AXIS_0 weight times AXIS_0 activation gives PARTIAL, then the
AllReduce), so `res->t_embd` (`dflash.cpp:797-800`) is MIRRORED. The decoder up to the head already runs
under tensor split: muse's older DFlash drafter uses the same layers.

With `tensor_split: [1, 1]` and V = 248,320 the head's slices are V0 = V1 = 124,160
(`llama-model.cpp:848-866`). The rotation in that code changes which device gets the larger piece when the
count is odd; it does not change the order: device j holds the j-th run along the axis.

### 2.2 The selector, node by node

`build_dflash2_selector`, `src/models/dflash.cpp:476-565`. V = n_vocab, T = n_tokens, k = 16, rank = 256.

| Node | Op | Shape | Today | With the fix |
|---|---|---|---|---|
| logits `cur` (:813) | MUL_MAT(head AXIS_1, hidden MIRRORED) | [V, T] | AXIS_0 {V0, V1} (`meta.cpp:585-591`) | same |
| (Gemma-style targets, :817-826) | SCALE, TANH | [V, T] | AXIS_0 (generic rules) | same |
| `candidates` (:497) | TOP_K(logits) | [k, T] I32 | **abort**, `meta.cpp:547` | MIRRORED, gathered node |
| `logits_rows` (:498) | RESHAPE | [1, V, T] | AXIS_1 {V0, V1} (`meta.cpp:643-648`) | same, a view of the slices |
| (:500) | GET_ROWS(logits_rows, candidates) | [1, k, T] | **would abort**: AXIS_1 with MIRRORED falls to `handle_generic`, which asserts (`meta.cpp:750-755`, :541) | MIRRORED, gathered node, reuses the first gather |
| `unary` (:499) | RESHAPE | [k, T] | | MIRRORED |
| `gate` (:501) | MUL_MAT(selector_hidden, t_embd) | [rank, T] | | MIRRORED (`meta.cpp:582`) |
| `cand_blk`, `unary_blk`, `gate_blk` | RESHAPE | | | MIRRORED |
| `cand_run`, `unary_run`, `gate_run` | VIEW, CONT | | | MIRRORED (`meta.cpp:703`) |
| `successor` (:521) | GET_ROWS(selector_successor, ids) | | | MIRRORED (generic) |
| `predecessor` (:524) | GET_ROWS(selector_predecessor, ids) | | | MIRRORED |
| `anchor_ids` (:549) | VIEW, CONT of the input tokens | I32 | | MIRRORED (inputs are, `meta.cpp:871`) |
| `cond`, `score` | REPEAT, MUL, MUL_MAT, REPEAT, ADD | | | MIRRORED |
| row (:537-540) | CPY (cast I32 to F32), RESHAPE, CONCAT, PAD | | | MIRRORED (`meta.cpp:575`, :769) |
| `packed` (:543-563) | FILL, CONCAT, RESHAPE | [n_embd, T] | | MIRRORED |

After `candidates` and `unary` nothing else touches a split tensor. The host reads `packed` from device 0
(`llama-context.cpp:2022-2030`; a MIRRORED read takes device 0, `meta.cpp:1956-1960`) and walks it on the CPU
(`common/speculative.cpp:1296-1320`; LLMVP's `walk_lattice`, `speculative_dflash.py:166-186`).

So two nodes need the fix, and the second one is why a top-k-only fix is not enough: with a perfect two-stage
top-k the graph still aborts one node later, at the lookup of the candidates' logits.

upstream-b13358's selector (`src/models/dflash2.cpp:119-213`) is the same chain with one optional SCALE,
TANH, SCALE on `score` (:180-183), all MIRRORED.

### 2.3 Not covered, and why

- **DSpark drafters** (`build_dspark_markov_head`, `dflash.cpp:296-407`) fail earlier and differently: they
  ADD a MIRRORED bias to a strided view of the split logits (:363-364), which no rule accepts, before their
  ARGMAX (:385). The gather would serve them (gather the logits, add mirrored) but that is a rule for binary
  ops, a separate change.
- **Reduced-vocabulary drafters** (`d2t`, `dflash.cpp:829-842`) fail at SET_ROWS, which asserts its data
  source is not split on axis 1 (`meta.cpp:757-762`). The Qwen3.8 drafter has no `d2t`.
- **A drafter with its own head** (ROOT_CAUSE.md, route 2) still gets AXIS_0 logits when it is loaded with the
  target's placement, because its own `output.weight` matches the same rule (`llama-model.cpp:593-597`).
  Route 2 needs the drafter on one plain device, which is a placement change in LLMVP
  (`speculative_dflash.py:212-216` copies the target's placement), not only a larger file. With this fix such
  a drafter runs under the target's placement as well.


## 3. The mechanism: what was weighed

### 3.1 Sizes

V = 248,320 F32, so one row is 993,280 bytes. LLMVP drafts `block + 1` rows a stream (the anchor and the
masks, `speculative_dflash.py:737-741`); `dflash.block_size` = 8 caps a block at 8 rows.

| Rows T | Case | Logits | Moved by the gather ([1,1]) | Gather memory on one card |
|---|---|---|---|---|
| 5 | 1 stream, block 4 (the scheme in the config) | 4.97 MB | 2.48 MB | 7.4 MB |
| 10 | 2 streams, block 4 | 9.93 MB | 4.97 MB | 14.9 MB |
| 16 | 2 streams, 8 rows a block | 15.89 MB | 7.95 MB | 23.8 MB |
| 128 | 16 streams, 8 rows a block | 127.1 MB | 63.6 MB | 190.7 MB |

A two-stage top-k would move 2 devices x 16 candidates x 8 bytes = 256 bytes a row.

Measured step times on this rig (`~/tmp/qwen38_cuda_20261220/`): tensor split, plain, 15.1 ms a step with one
stream writing and 17.8 ms with two; layer split, 22.2 ms standing down and 39.3 ms drafting block 4.
A drafting step under tensor split should land near 28 to 33 ms (a guess, as in ROOT_CAUSE.md).

What the copy costs is **not measured**. LLMVP does not set `GGML_CUDA_P2P`, so `cudaMemcpyPeerAsync` runs
without peer access and the driver stages through host memory; at an assumed 3 to 6 GB/s that is 0.4 to
0.8 ms for 2.48 MB, with peer access over NVLink perhaps 0.1 to 0.25 ms. Against a 28 to 33 ms step: about 1
to 3 % at one stream, 2 to 5 % at two streams without peer access. Section 9.2 measures it before anything
is concluded.

### 3.2 The candidates

| | A. Gather to one device, compute there, broadcast (**chosen**) | B. Two-stage top-k, plus a sparse GET_ROWS | C. Pad with zeros, existing AllReduce | D. Gather to every device |
|---|---|---|---|---|
| Bytes across the link, T = 5 | 2.48 MB + two results of 320 bytes | about 3 KB | 2 x 4.97 MB, as BF16 | 4.97 MB |
| Ops made valid | all 14 per-row ops and GET_ROWS | TOP_K and GET_ROWS only | all | all |
| New work per device | one CONCAT | TOP_K, GET_ROWS, two casts, SCALE with bias, CLAMP, PAD, CONCAT, ADD: about 25 extra nodes over the two graph nodes | PAD | one CONCAT each |
| Equal to one device | the same kernel on the same bytes | the same set; the order differs; the float sums of other per-row ops would not match | **no**: BF16 | each device sorts alone: where the kernel has no order (b13358) the copies differ |
| Mirrors agree | by construction (one result, copied) | by construction | yes | not guaranteed |

### 3.3 Why A

1. **The whole graph, not one node.** The selector has two nodes that need whole rows of the same logits, and
   the second is not a top-k. B needs a second mechanism for it (each device looks up the candidates it owns,
   out-of-range ones as zero, then an exact sum) and still leaves ARGMAX, ARGSORT and the sums to a third.
   A is one rule and one step.
2. **Exactness is free.** The gather device runs its own kernel on a bit-identical copy of the full rows.
   Whatever a single device would have returned for those logits, it returns. B can only promise the same set
   of indices.
3. **It fits what the meta backend already does.** Today the backend runs the graph in subgraphs and puts a
   communication step between them (the AllReduce, `meta.cpp:2447-2476`), built from small one-node helper
   graphs and scratch buffers (`meta.cpp:2302-2444`). A is a second kind of that step with the same parts.
   NCCL names the same pair of collectives (AllReduce, AllGather).
4. **Cost is small where the rig runs** (two seats, block 4) and the costlier case has an answer that does not
   need a redesign: section 11 specifies B as a reduction placed before the same gather, to be built only if
   section 9.2 measures more than 3 % of a drafting step.

Why not D: half of D's bytes and half its sorting buy nothing, and D lets two devices pick different orders
for the same candidates. In this graph that would be harmless (each device stays consistent with itself and
only device 0 is read), in general it is not.

Compared with the two cheap routes of ROOT_CAUSE.md: mirroring the head costs 417 MiB a card and must be
decided when the target loads, before any drafter is attached; a self-contained drafter needs the placement
change of section 2.3. Neither helps any other graph.


## 4. The change

All in `ggml/src/ggml-backend-meta.cpp`. Terms: a *slice* is one device's part of a split tensor (the meta
backend's "simple tensor"); the *gather device* is where a source is made whole; a *gathered node* is a node
computed there.

### 4.1 Which nodes are gathered: one function

Insert after the forward declaration at :492 (the three lines before and after are identical in b13358):

```cpp
// Ops that read whole rows: every element along dim 0 of the source has to be on the device that computes them.
// Keep in sync with the ops that use handle_per_row in ggml_backend_meta_get_split_state.
static bool ggml_backend_meta_op_is_per_row(enum ggml_op op) {
    switch (op) {
        case GGML_OP_SUM_ROWS:
        case GGML_OP_CUMSUM:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            return true;
        default:
            return false;
    }
}

// Sources of tensor that have to be gathered onto one device before tensor can be computed, as a bitmask over tensor->src:
//   - an op that reads whole rows, with a source that is split along dim 0 (each device holds a part of every row)
//   - GET_ROWS from a source whose rows (dim 1) are split across the devices, with indices that every device has
// One device receives the other devices' slices, computes the node alone, and its result is copied to the other
// devices, so such a node is MIRRORED. src_ss holds the split states of the sources (GGML_MAX_SRC entries).
static uint32_t ggml_backend_meta_gather_mask(const struct ggml_tensor * tensor, const struct ggml_backend_meta_split_state * src_ss) {
    if (tensor->view_src != nullptr) {
        return 0; // an in-place op would write its result into the split source
    }
    auto can_gather = [&](int i) -> bool {
        const ggml_tensor * src = tensor->src[i];
        return src_ss[i].n_segments == 1 && src_ss[i].nr[0] == 1 && !ggml_is_quantized(src->type) && ggml_is_contiguous(src);
    };
    if (tensor->op == GGML_OP_GET_ROWS) {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && can_gather(0)) {
            return 1u << 0;
        }
        return 0;
    }
    if (!ggml_backend_meta_op_is_per_row(tensor->op)) {
        return 0;
    }
    uint32_t mask = 0;
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
            continue;
        }
        if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            if (!can_gather(i)) {
                return 0;
            }
            mask |= 1u << i;
        } else if (src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return 0; // every other source has to be whole on the device that computes the node
        }
    }
    return mask;
}
```

The 14 ops are exactly the cases that call `handle_per_row` in both trees (b11372 :900-906, :917-923,
:1003-1006, :1056-1059; b13358 :1047-1051, :1065-1069, :1154-1155, :1208-1209). The switch itself is not
edited, which keeps the patch away from the lines that differ between the trees.

A source is gathered only when its state has one segment and no repetition. The logits always do: the
mul_mat rule resets both (`meta.cpp:588-589`) and the reshape to [1, V, T] returns `nr` = 1 (:646-647).
A fused, segmented tensor (QKV) interleaves the devices' pieces; gathering that is not designed, and such a
node keeps today's assert.

### 4.2 The two rules

`handle_per_row` (:546-549) becomes:

```cpp
    auto handle_per_row = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(ggml_backend_meta_op_is_per_row(tensor->op));
        if (ggml_backend_meta_gather_mask(tensor, src_ss.data()) != 0) {
            // the sources that are split along dim 0 are gathered onto one device, see ggml_backend_meta_graph_compute
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };
```

`handle_get_rows` (:750-755) gains the middle statement:

```cpp
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (ggml_backend_meta_gather_mask(tensor, src_ss.data()) != 0) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
```

Nothing else in the split-state code changes. `ggml_backend_meta_buffer_init_tensor_impl` (:1184-1315) is not
edited: it creates the gathered node's slices with the full MIRRORED shape on every device, and its rule
that switches off a node whose source slice is empty (:1291-1310) is overridden for the gather device in 4.4.

### 4.3 State kept by the backend

In `struct ggml_backend_meta_context` (:1786), after `uid` (:1814):

```cpp
    // Gathered nodes, see ggml_backend_meta_gather_mask. Rebuilt with the subgraphs.
    struct gather {
        int                        i_node  = -1;      // the node that reads the source
        int                        i_src   = -1;      // which of its sources
        size_t                     j_dev   = 0;       // the gather device
        const ggml_tensor *        src     = nullptr; // the source (meta tensor)
        int                        axis    = -1;      // its split axis
        int64_t                    ne[GGML_BACKEND_META_MAX_DEVICES] = {0}; // its slice sizes along the axis
        bool                       single  = false;   // one device holds all of it: nothing to copy
        int                        i_alias = -1;      // >= 0: the same bytes as gathers[i_alias], nothing to copy
        std::vector<ggml_tensor *> slices;            // per device: its slice, nullptr if empty
        std::vector<ggml_tensor *> copies;            // per device: that slice on j_dev, nullptr for j_dev and empty slices
        std::vector<ggml_cgraph *> cgraphs;           // one CONCAT each, in order; the last one writes `whole`
        ggml_tensor *              whole   = nullptr; // the source in one piece on j_dev
    };
    struct gathered_node {
        int              i_node = -1;
        size_t           j_dev  = 0;
        std::vector<int> gathers; // indices into `gathers`
    };
    std::vector<gather>                  gathers;
    std::vector<gathered_node>           gathered_nodes;
    std::vector<int>                     subgraph_gathered; // per subgraph: index into gathered_nodes, or -1
    std::vector<uint8_t>                 subgraph_reduce;   // per subgraph: AllReduce its last node afterwards
    ggml_context_ptr                     ctx_gather;        // the tensors and graphs of the gathers
    std::vector<ggml_backend_buffer_ptr> bufs_gather;       // per device: memory for the copies and the whole sources
    int                                  debug = 0;         // GGML_META_DEBUG
```

In the constructor: `bufs_gather.resize(n_devs);` and `debug` from `getenv("GGML_META_DEBUG")` as the buffer
context does (:448-449).

### 4.4 Planning, inside `if (needs_rebuild)`

Insert after the loop that fills `bcj.nodes` (it ends at :2033), before the block that opens at :2035.
`node_gathered` must stay in scope for the subgraph loop.

```cpp
        std::vector<int> node_gathered(cgraph->n_nodes, -1); // per node: index into gathered_nodes
        backend_ctx->gathers.clear();
        backend_ctx->gathered_nodes.clear();

        auto root_of = [](const ggml_tensor * t) { return t->view_src != nullptr ? t->view_src : t; };
        auto period  = [](const ggml_tensor * t, int axis) { return axis + 1 < GGML_MAX_DIMS ? t->nb[axis + 1] : ggml_nbytes(t); };

        // An earlier gather on the same device that already holds the bytes g needs.
        auto find_alias = [&](const ggml_backend_meta_context::gather & g) -> int {
            const ggml_tensor * root = root_of(g.src);
            for (int k = 0; k < (int) backend_ctx->gathers.size(); k++) {
                const auto & o = backend_ctx->gathers[k];
                if (o.single || o.i_alias >= 0 || o.j_dev != g.j_dev) { continue; }
                if (root_of(o.src) != root || o.src->view_offs != g.src->view_offs || o.src->type != g.src->type) { continue; }
                if (ggml_nbytes(o.src) != ggml_nbytes(g.src) || period(o.src, o.axis) != period(g.src, g.axis)) { continue; }
                bool same = true;
                for (size_t j = 0; j < n_backends; j++) {
                    same = same && o.ne[j] * (int64_t) o.src->nb[o.axis] == g.ne[j] * (int64_t) g.src->nb[g.axis];
                }
                // nothing may have written the source in between: in-place ops are views of it with an op of their own
                for (int n = o.i_node; same && n < g.i_node; n++) {
                    const ggml_tensor * t = cgraph->nodes[n];
                    const bool pure_view = t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
                                           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
                    same = t != root && !(t->view_src == root && !pure_view);
                }
                if (same) { return k; }
            }
            return -1;
        };

        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            if (!ggml_backend_buffer_is_meta(node->buffer) || ggml_nelements(node) == 0 || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            ggml_backend_meta_split_state src_ss[GGML_MAX_SRC];
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                const ggml_tensor * src = node->src[s];
                src_ss[s] = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                if (src != nullptr && src != node && ggml_backend_buffer_is_meta(src->buffer)) {
                    src_ss[s] = ggml_backend_meta_get_split_state(src, /*assume_sync =*/ true);
                }
            }
            const uint32_t mask = ggml_backend_meta_gather_mask(node, src_ss);
            if (mask == 0) {
                continue;
            }
            GGML_ASSERT(ggml_backend_meta_get_split_state(node, /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

            ggml_backend_meta_context::gathered_node gn;
            gn.i_node = i;
            bool have_dev = false;
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if ((mask & (1u << s)) == 0) {
                    continue;
                }
                const ggml_backend_meta_split_state & ss = src_ss[s];
                if (!have_dev) {
                    // the device with the largest slice receives the others, the lowest index on a tie
                    gn.j_dev = 0;
                    for (size_t j = 1; j < n_backends; j++) {
                        if (ss.ne[j] > ss.ne[gn.j_dev]) { gn.j_dev = j; }
                    }
                    have_dev = true;
                }
                ggml_backend_meta_context::gather g;
                g.i_node = i;
                g.i_src  = s;
                g.j_dev  = gn.j_dev;
                g.src    = node->src[s];
                g.axis   = ss.axis;
                g.slices.assign(n_backends, nullptr);
                g.copies.assign(n_backends, nullptr);
                size_t n_slices = 0;
                for (size_t j = 0; j < n_backends; j++) {
                    g.ne[j] = ss.ne[j];
                    if (ss.ne[j] > 0) {
                        g.slices[j] = ggml_backend_meta_buffer_simple_tensor(g.src, j);
                        GGML_ASSERT(g.slices[j] != nullptr && ggml_is_contiguous(g.slices[j]));
                        n_slices++;
                    }
                }
                g.single  = n_slices == 1 && g.slices[g.j_dev] != nullptr;
                g.i_alias = g.single ? -1 : find_alias(g);
                gn.gathers.push_back((int) backend_ctx->gathers.size());
                backend_ctx->gathers.push_back(std::move(g));
            }
            node_gathered[i] = (int) backend_ctx->gathered_nodes.size();
            backend_ctx->gathered_nodes.push_back(std::move(gn));
        }
```

Then create the tensors, the graphs and the memory, in the same inserted block:

```cpp
        backend_ctx->ctx_gather.reset();
        if (!backend_ctx->gathers.empty()) {
            const ggml_init_params params = {
                /*.mem_size   =*/ backend_ctx->gathers.size() *
                                  (2*n_backends*ggml_tensor_overhead() + n_backends*ggml_graph_overhead_custom(1, /*grads =*/ false)),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            backend_ctx->ctx_gather.reset(ggml_init(params));
            ggml_context * ctx = backend_ctx->ctx_gather.get();

            struct placed { ggml_tensor * t; size_t j; size_t offs; };
            std::vector<placed> placed_tensors;
            std::vector<size_t> arena_size(n_backends, 0);
            auto place = [&](ggml_tensor * t, size_t j) {
                ggml_backend_t backend = backend_ctx->backend_configs[j].backend;
                const size_t size = ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(backend), t);
                placed_tensors.push_back({t, j, arena_size[j]});
                arena_size[j] += GGML_PAD(size, ggml_backend_get_alignment(backend));
            };

            for (auto & g : backend_ctx->gathers) {
                if (g.single) {
                    g.whole = g.slices[g.j_dev]; // the device already holds all of it
                    continue;
                }
                if (g.i_alias >= 0) {
                    g.whole = ggml_new_tensor(ctx, g.src->type, GGML_MAX_DIMS, g.src->ne); // a second header on the same memory
                    continue;
                }
                ggml_backend_t backend_dev = backend_ctx->backend_configs[g.j_dev].backend;
                ggml_tensor * acc = nullptr;
                for (size_t j = 0; j < n_backends; j++) { // device order is the order along the split axis
                    ggml_tensor * part = g.slices[j];
                    if (part == nullptr) {
                        continue;
                    }
                    if (j != g.j_dev) {
                        ggml_tensor * copy = ggml_new_tensor(ctx, part->type, GGML_MAX_DIMS, part->ne);
                        for (int d = 0; d < GGML_MAX_DIMS; d++) {
                            copy->nb[d] = part->nb[d];
                        }
                        place(copy, g.j_dev);
                        g.copies[j] = copy;
                        part = copy;
                    }
                    if (acc == nullptr) {
                        acc = part;
                        continue;
                    }
                    acc = ggml_concat(ctx, acc, part, g.axis);
                    acc->flags |= GGML_TENSOR_FLAG_COMPUTE;
                    GGML_ASSERT(ggml_backend_supports_op(backend_dev, acc));
                    place(acc, g.j_dev);
                    ggml_cgraph * cgraph_cat = ggml_new_graph_custom(ctx, 1, /*grads =*/ false);
                    cgraph_cat->nodes[0] = acc;
                    cgraph_cat->n_nodes  = 1;
                    g.cgraphs.push_back(cgraph_cat);
                }
                g.whole = acc;
                GGML_ASSERT(ggml_are_same_shape(g.whole, g.src));
            }

            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_buffer_ptr & buf = backend_ctx->bufs_gather[j];
                if (arena_size[j] > 0 && (!buf || ggml_backend_buffer_get_size(buf.get()) < arena_size[j])) {
                    ggml_backend_t backend = backend_ctx->backend_configs[j].backend;
                    ggml_backend_synchronize(backend); // nothing queued may still read the old memory
                    buf.reset(ggml_backend_alloc_buffer(backend, arena_size[j]));
                    GGML_ASSERT(buf);
                }
            }
            for (const placed & p : placed_tensors) {
                ggml_backend_buffer_t buf = backend_ctx->bufs_gather[p.j].get();
                ggml_backend_tensor_alloc(buf, p.t, (char *) ggml_backend_buffer_get_base(buf) + p.offs);
            }
            for (auto & g : backend_ctx->gathers) {
                if (g.i_alias >= 0) {
                    const ggml_tensor * whole = backend_ctx->gathers[g.i_alias].whole;
                    ggml_backend_tensor_alloc(whole->buffer, g.whole, whole->data);
                }
            }
            // the gather device reads the whole sources and computes the node, the other devices do not compute it
            for (const auto & gn : backend_ctx->gathered_nodes) {
                ggml_tensor * node_dev = backend_ctx->backend_configs[gn.j_dev].nodes[gn.i_node];
                node_dev->flags |= GGML_TENSOR_FLAG_COMPUTE;
                for (const int ig : gn.gathers) {
                    node_dev->src[backend_ctx->gathers[ig].i_src] = backend_ctx->gathers[ig].whole;
                }
            }
        }
```

Notes for the implementer:

- Every CONCAT has its own one-node graph, as the AllReduce helpers do (:2348-2350, :2383-2385). Do not put
  two helper nodes in one graph: those graphs have no use counts (the FIXME at :2322) and a backend may look
  them up for longer graphs.
- The helper tensors and graphs are persistent (they live in `ctx_gather` until the next rebuild), unlike
  the AllReduce helpers that are refilled at each compute. The gathered node's source pointer is rewired to
  them once, here.
- Slices are found from the meta tensors (`ggml_backend_meta_buffer_simple_tensor`), never from the node's
  own source pointer, so a second rebuild of the same graph plans correctly after the first rewiring.
- With `debug > 0` log one `GGML_LOG_DEBUG` line a gathered node: the node's name and op, the gather device,
  and for each source its name, the bytes copied and whether it is `single` or an alias.

### 4.5 Subgraphs

The loop at :2193-2233 gains a branch and a guard; its two bookkeeping lines move into a small lambda.
Before the loop:

```cpp
            backend_ctx->subgraph_gathered.assign(cgraph->n_nodes, -1);
            backend_ctx->subgraph_reduce  .assign(cgraph->n_nodes, 1);
            auto close_subgraph = [&](const int i_gathered, const bool reduce) {
                for (size_t j = 0; j < n_backends; j++) {
                    backend_ctx->backend_configs[j].cgraphs[n_subgraphs].offset = i_start;
                }
                backend_ctx->subgraph_gathered[n_subgraphs] = i_gathered;
                backend_ctx->subgraph_reduce  [n_subgraphs] = reduce;
                n_subgraphs++;
            };
```

(`i_start` is declared before the lambda.) In the loop, straight after the host-view `continue` (:2196-2198):

```cpp
                if (node_gathered[i] >= 0) {
                    // a gathered node is a subgraph of its own: its sources are gathered before it and its result is
                    // copied to the other devices after it, there is nothing to reduce on either side
                    if (i > i_start) {
                        close_subgraph(-1, /*reduce =*/ false);
                        i_start = i;
                    }
                    close_subgraph(node_gathered[i], /*reduce =*/ false);
                    i_start = i + 1;
                    continue;
                }
```

After `const int i_delayed = get_i_delayed(i);` (:2208):

```cpp
                for (int ii = i + 1; ii <= i_delayed; ii++) {
                    GGML_ASSERT(node_gathered[ii] < 0 && "a gathered node inside a delayed AllReduce is not supported");
                }
```

The existing tail of the loop (:2227-2232) becomes `close_subgraph(-1, /*reduce =*/ true); i_start = i + 1;`.

Why the guard: the delay is not only an optimisation. For the MoE bias pattern (:2078-2085) reducing early
would add the bias once per device, so falling back to "reduce at once" is not available. In the drafter the
delayed spans end at the first consumer of the PARTIAL node, far before the selector; the assert is for
graphs nobody has written yet.

### 4.6 Execution

Before the loop at :2447:

```cpp
    auto gather_sources = [&](const ggml_backend_meta_context::gathered_node & gn) -> ggml_status {
        auto & bcd = backend_ctx->backend_configs[gn.j_dev];
        for (const int ig : gn.gathers) {
            const auto & g = backend_ctx->gathers[ig];
            for (size_t j = 0; j < n_backends; j++) {
                if (g.copies[j] != nullptr) {
                    ggml_backend_tensor_copy_async(backend_ctx->backend_configs[j].backend, bcd.backend, g.slices[j], g.copies[j]);
                }
            }
            for (ggml_cgraph * cgraph_cat : g.cgraphs) {
                const ggml_status status = ggml_backend_graph_compute_async(bcd.backend, cgraph_cat);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    };
```

At the top of the loop body:

```cpp
        const int i_gathered = backend_ctx->subgraph_gathered[i];
        if (i_gathered >= 0) {
            const auto & gn  = backend_ctx->gathered_nodes[i_gathered];
            auto       & bcd = backend_ctx->backend_configs[gn.j_dev];
            ggml_status status = gather_sources(gn);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            status = ggml_backend_graph_compute_async(bcd.backend, bcd.cgraphs[i].cgraph_main);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            for (size_t j = 0; j < n_backends; j++) {
                if (j != gn.j_dev) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    ggml_backend_tensor_copy_async(bcd.backend, bcj.backend, bcd.nodes[gn.i_node], bcj.nodes[gn.i_node]);
                }
            }
            continue;
        }
```

and the condition at :2456 becomes
`if (n_backends > 1 && i < backend_ctx->n_subgraphs - 1 && backend_ctx->subgraph_reduce[i])`.

The gathered node's subgraph is computed on the gather device only; the other devices' one-node graphs for
it are never submitted. On CUDA the order is safe without a host synchronisation: a copy is queued on the
sending device's stream after its work, and the receiving stream waits on the copy's event
(`ggml-cuda.cu:2578-2587`). A backend without `cpy_tensor_async` falls back to synchronise and copy through
the host (`ggml-backend.cpp:665-669`).

For the drafter at T = 5 the whole of it is, per draft: one copy of 2.48 MB, one CONCAT writing 4.97 MB, the
TOP_K on device 0, a 320-byte copy, the GET_ROWS on device 0 (its source is an alias of the first gather),
a 320-byte copy.

### 4.7 Why existing graphs cannot change

- `ggml_backend_meta_gather_mask` returns non-zero only for (a) a per-row op with a source in state AXIS_0,
  or (b) GET_ROWS with source AXIS_1 and MIRRORED indices. Case (a) with the split source in slot 0 hits
  `GGML_ASSERT` at :547 today. Case (b) reaches `handle_generic` with two different states and hits
  `GGML_ASSERT` at :541 today. The one remaining case, a split second source (COUNT_EQUAL, the two `_BACK`
  ops, cross-entropy), silently computed nonsense today and is in no inference graph.
- With no gathered node, `subgraph_gathered` is all -1 and `subgraph_reduce` all 1: the subgraphs, their
  order and the reductions are those of today, statement for statement.

So a config without a DFlash2 drafter must produce byte-identical output on the new bundle (checked in 9.3).


## 5. Exactness

**What is promised.** A gathered node returns what the gather device's kernel returns for the bit-identical
whole source. The copies are `cudaMemcpyPeerAsync`; the CONCAT kernel moves 4-byte words without interpreting
them (`ggml-cuda/concat.cu:224-240`, `concat_cuda<uint32_t>`), so NaN payloads and negative zeros survive; the
broadcast is a copy. Nothing passes through the BF16 path.

**Global indices.** The slices are joined in device order, which is the order along the split axis: that is
how the host already reads and writes split tensors (`meta.cpp:1503-1512`, :1631-1640). The top-k then runs
on the full row, so its indices are global by construction. There is no per-slice offset to add and none to
get wrong.

**Uneven slices.** Slice sizes come from the source's split state (`ne[j]`), whatever the `tensor_split`
ratios and whether or not the vocabulary divides. An empty slice is skipped. If one device holds everything
(`tensor_split: [1, 0]`, or a meta device of one card) nothing is copied and the node is computed where the
data is; a one-card "tensor split" aborts on this graph today and runs with the fix.

**Segments.** Only sources with `n_segments == 1` and `nr[0] == 1` are gathered (4.1). The logits always are.

**Order and ties of the top-k.** The contract gives no order. On the rig's build the kernel is a full
descending sort: the same sorted list a single 3090 returns, for any row whose top values are distinct.
Among exactly equal values the order, and at the k-th place the choice, can differ between any two runs
that take different sort paths (the kernel picks a different CUB sort for one row, for several rows, and
under CUDA-graph capture, `ggml-cuda/argsort.cu`); that is as true on one device as here. In the newer trees
the order is unspecified from run to run on a single device. This is why the test compares candidate *sets*
and compares the lattice by candidate id (9.1), and why the result is computed once and copied rather than
computed on each device.

**The walk does not depend on the order.** The CPU takes `max_element` over a candidate's scores and reads
the token at that index (`common/speculative.cpp:1302-1317`); a different order of the same candidates gives
the same tokens except on an exact tie of two scores.

**What "equal to a single device" does not mean.** The logits themselves are not those of a layer-split run:
tensor split rounds every reduced activation to BF16 in both models (section 1, point 2) and computes the
head in two pieces. That is true of every tensor-split config today and is what the perplexity gate covers.
The claim here is about the selector given the logits.

**Speculative decoding stays lossless in the usual sense.** The target verifies every drafted token; a
different draft only changes speed. Whether greedy output is *byte*-identical with and without the drafter
depends on whether the target's logits for a position are the same in a 5-row verify batch as in a 1-row
step, which this change does not touch. Section 9.4 measures it and says what to accept.


## 6. Where the change lives, and what upstream would see

Only the meta backend: a predicate, two three-line rule edits, a planning block, a branch in the subgraph
loop and a branch in the execution loop: roughly 250 lines in one file, plus the test. No new graph node,
no new op, no backend kernel, no public API. The model code is untouched, so the old `dflash.cpp` and the
new `dflash2.cpp` need nothing.

Shaped for upstream: it generalises a rule that is an assert today, uses the backend's own vocabulary
(subgraphs, a communication step between them, one-node helper graphs, per-device scratch buffers), keeps the
generic path on the public copy API as the AllReduce fallback does, and comes with a test in the style of
`test-backend-allreduce.cpp`. Two things an upstream reviewer may ask for, both left out on purpose:

- a backend hook `ggml_backend_comm_allgather_tensor` beside `..._allreduce_tensor` (NCCL has AllGather).
  The generic path is enough for two cards; the hook is an optimisation.
- in the newer trees, giving the gathered node the state NONE on the gather device (b13358 made NONE a real
  state, "the entire data is on a single device", `upstream-b13358/ggml/include/ggml-backend.h:424`).
  Everything downstream would then stay on that device and the broadcast would go away. fork-b11372 has no
  such state (`meta.cpp:1159` asserts against it), so the portable form is MIRRORED plus a broadcast.


## 7. Portability

| | fork-b11372 (`cb7934c52`) | upstream-b13358 (`08c00f2be`) and -slots (`15a403625`) |
|---|---|---|
| Selector code | `src/models/dflash.cpp:476-565` | `src/models/dflash2.cpp:119-213` (identical in -slots) |
| `ggml-backend-meta.cpp` | 2,524 lines | 2,767 lines, byte-identical between the two |
| forward declaration (4.1 anchor) | :492 | :523 |
| `handle_per_row` / `handle_get_rows` | :546 / :750 | :586 / :821, same text |
| `struct ggml_backend_meta_context`, `uid` | :1786, :1814 | :2003, :2031, same text |
| node-mapping loop ends | :2031-2033 | :2268-2270 |
| subgraph loop | :2193-2234 | :2436-2477, same text |
| execution loop, reduce condition | :2447, :2456 | :2690, :2699, same text |
| NONE state | bookkeeping only | a real state; such sources never reach the rules (returned before the op switch), and the mask returns 0 for them |
| CUDA top-k | full argsort, sorted | radix select or CUB, unordered |
| `tests/CMakeLists.txt` | `llama_build(test-backend-ops.cpp)` | `llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)`; has `test-backend-allreduce.cpp` |

upstream-b12902 (bundle `moe-stream-ds41`'s tree) has the newer meta backend with the same anchors
(:586, :821, :2434, :2697); it was not asked for and was not checked further.

The places where the two files differ (b11372 :2024-2026, :2072-2102, :2265-2266 and the view rules) are not
touched and are more than three lines from every hunk, so **one patch for `ggml-backend-meta.cpp` should
apply to all three trees** with line offsets. Verify, read-only:

    git -C /home/lah-rb/build/ouro_trees/upstream-b13358       apply --check <0001.patch>
    git -C /home/lah-rb/build/ouro_trees/upstream-b13358-slots apply --check <0001.patch>

Keep the test in a second patch: its CMake line differs per tree (`LINK ggml` exists only in the newer
`llama_build`).

One thing to know about fork-b11372 only: when the node count rises it recreates the per-device subgraph
objects for the *current* number of subgraphs, not the maximum (`meta.cpp:2265-2267`); b13358 fixed this
(`:2508-2510`). A graph with more nodes but fewer subgraphs, followed by one with more subgraphs, would use
freed objects. The drafter's graphs do not come in that order (the draft graph has both the most nodes and
the most subgraphs), and the fix adds at most four subgraphs to it. Do not fold b13358's two-line fix into
patch 0001 (it would stop applying to b13358); if a crash ever points there, it is a separate patch for
b11372.


## 8. Building it

**Disk first.** `/home` has 1.6 GB free. Put the worktree, its builds and the bundle on `/mnt/rockolmo2`.

    # the fork tree's repository: /home/lah-rb/build/llama-cpp-python-040/.git/modules/vendor/llama.cpp
    # (fork-b11372 is a worktree of it; `worktree add` writes repository metadata only, not that tree)
    mkdir -p /mnt/rockolmo2/build/ouro_trees /mnt/rockolmo2/llmvp_backends
    git -C /home/lah-rb/build/ouro_trees/fork-b11372 worktree add -b meta-gather \
        /mnt/rockolmo2/build/ouro_trees/fork-b11372-gather cb7934c52

Work and commit on `meta-gather` (two commits: the meta backend, the test). Write the patches from them:

    git -C <worktree> format-patch cb7934c52 -o /home/lah-rb/tmp/dflash2_tsplit/patches/

`build_bundle.py --patches` only *records* patch paths in the manifest ("patch scripts already applied to
--tree", `ouro_llama/build_bundle.py:190-195`); it does not apply them. The committed worktree is what is
built:

    cd /home/lah-rb/Repos/ouroboros/llmvp && .venv/bin/python llmvp.py --build-bundle \
        --name fork-b11372-gather --tree /mnt/rockolmo2/build/ouro_trees/fork-b11372-gather \
        --bundles-root /mnt/rockolmo2/llmvp_backends --jobs 8 \
        --cmake-arg=-DLLAMA_BUILD_TESTS=ON \
        --patches /home/lah-rb/tmp/dflash2_tsplit/patches/0001-*.patch /home/lah-rb/tmp/dflash2_tsplit/patches/0002-*.patch
    ln -s /mnt/rockolmo2/llmvp_backends/fork-b11372-gather /home/lah-rb/llmvp_backends/fork-b11372-gather

- `-DLLAMA_BUILD_TESTS=ON` after the builder's own `OFF` only adds test targets to the same build tree; the
  builder still builds only the libraries. The test and the gate tools then cost no second CUDA compile:
  `cmake --build <worktree>/build --target test-backend-meta-gather llama-perplexity llama-completion`.
  If that flag makes the configure step fail, drop it and configure a second build directory for the test.
- The new name is a new directory and a new symlink. `~/llmvp_backends/fork-b11372` and
  `~/llmvp_backends/default` are not touched. A config may also name the bundle by absolute path
  (`ouro_llama/_lib.py:360-362`).
- The compile is CPU work only. Keep `--jobs` low and run it in its own systemd scope: a server is using the
  machine tonight.


## 9. Tests

Ordered by what they need. T0 needs no GPU. T1 needs both cards for seconds and a few hundred MB (a CUDA
context on each); ask before running it beside the overnight run. T2 to T4 load the 14 GB model and need
the cards to themselves, LLMVP stopped.

### 9.1 T0 and T1: `tests/test-backend-meta-gather.cpp`

A standalone program on the public ggml API (`ggml.h`, `ggml-alloc.h`, `ggml-backend.h`, `ggml-cpp.h`), no
libllama needed, modelled on `upstream-b13358/tests/test-backend-allreduce.cpp`: `test` mode returns 0 or 1
and prints one line a case; `perf` mode prints times. Register it with `llama_build(test-backend-meta-gather.cpp)`
next to `test-backend-ops` (build only: it needs devices).

**Devices.** Default: all GPU and IGPU devices, as that test does. `-d name,name` picks devices by name.
`--cpu N` builds the meta device from N copies of the CPU device. Whether the meta backend runs on CPU
devices is not known (`test-llama-archs.cpp:820` says CPU devices "cannot be used in tensor split mode", and
llama.cpp skips them); nothing in the meta backend's code that I read forbids it. Try it: if it works it is
the GPU-free test for tonight and the only way here to run three devices. If it fails inside existing meta
code, record where and move on; do not repair the meta backend for CPU.

**The split-state callback.** By tensor name, everything else MIRRORED:

```cpp
struct split_config {                 // one per case, heap-allocated and never freed:
    std::vector<float> shares;        // meta devices are cached by (devices, callback, userdata) for the process
    std::map<std::string, ggml_backend_meta_split_axis> axes;
};
static ggml_backend_meta_split_state test_get_split_state(const ggml_tensor * tensor, void * userdata) {
    const split_config * cfg = (const split_config *) userdata;
    ggml_backend_meta_split_state ss;
    memset(&ss, 0, sizeof(ss));
    ss.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED; ss.nr[0] = 1; ss.n_segments = 1;
    auto it = cfg->axes.find(tensor->name);
    if (it != cfg->axes.end()) {
        ss.axis = it->second;
        const int64_t ne = tensor->ne[ss.axis];
        double total = 0.0, acc = 0.0;
        for (float s : cfg->shares) { total += s; }
        int64_t low = 0;
        for (size_t j = 0; j + 1 < cfg->shares.size(); j++) {
            acc += cfg->shares[j];
            const int64_t high = (int64_t) (ne * acc / total);
            ss.ne[j] = high - low;
            low = high;
        }
        ss.ne[cfg->shares.size() - 1] = ne - low;
    }
    return ss;
}
```

**One run** of a graph builder on a backend `B` with buffer type `BT` (the meta backend and its buffer type
from `ggml_backend_dev_init(meta_dev, nullptr)` / `ggml_backend_dev_buffer_type(meta_dev)`, or one plain
device for the reference):

1. leafs: a `no_alloc` context, named tensors, `ggml_backend_alloc_ctx_tensors_from_buft(ctx, BT)`,
   `ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS)`, then `ggml_backend_tensor_set`.
   (The callback is asked while the buffer is allocated, when its usage is not yet COMPUTE, `meta.cpp:838`.)
2. graph: a second `no_alloc` context, the builder returns the outputs, `ggml_set_output` and
   `ggml_build_forward_expand` on each;
3. `ggml_gallocr_new(BT)`, `ggml_gallocr_alloc_graph`, `ggml_backend_graph_compute(B, gf)`;
4. `ggml_backend_tensor_get` for each output.

**Reference.** A case is run on the meta device and on one plain device with identical leaf bytes. Where the
split source is computed inside the graph (the MUL_MAT with a head split on axis 1), its values differ in the
last bits between two half-size products and one full product, so the reference run takes the meta run's
logits (read back through the existing AXIS_0 path) as a leaf instead of computing them. Top-k and GET_ROWS
are also checked on the host from those logits (`std::partial_sort`, direct indexing).

**Cases.** Random data from a fixed seed, values distinct by construction. Shares `{1,1}`, `{3,1}`, `{1,3}`,
`{1,0}`, `{0,1}` (the last puts the gather on device 1 and the read on device 0: it tests the broadcast).

| # | Graph | Checked |
|---|---|---|
| 1 | `x` [1003, 7] a leaf in state AXIS_0; TOP_K k = 16 | per-row index sets equal to the host's and to the reference; on a sorted-output kernel also the order |
| 2 | same `x`; ARGMAX, ARGSORT both orders, SUM_ROWS, MEAN, CUMSUM, RMS_NORM, L2_NORM, NORM | bitwise equal to the reference; if a kernel is not bitwise repeatable on one device, report it and use 1e-6 relative |
| 3 | `t` [1, 1003, 7] AXIS_1, `idx` [16, 7] I32 MIRRORED, ids including 0, V0-1, V0, V-1; GET_ROWS | bitwise equal to direct indexing |
| 4 | the selector in miniature (below) | see below |
| 5 | TOP_K(x) then GET_ROWS(RESHAPE(x), top) | as 1 and 3; this is the alias path |
| 6 | TOP_K(x); `y = ggml_scale_inplace(x, 2)`; GET_ROWS(RESHAPE(y), top) | values are twice the logits: a stale alias would return them unscaled |
| 7 | V = 20, k = 16, shares `{3,1}` (a slice smaller than k) | as 1 |
| 8 | V = 248,320, T in {5, 10, 40}, head [64, V] AXIS_1 times `h` [64, T]; TOP_K k = 16 and the GET_ROWS | as 1 and 3, and `perf`: ms an iteration on the meta device and on one device, the difference, the bytes copied |

Case 4 is `build_dflash2_selector` transcribed with n_embd = 64, V = 1003, rank = 8, top_k = 4 (n_embd must be
at least top_k x (top_k + 1)), 4 tokens a block, 3 blocks, T = 12. Leafs: `head` [64, V] (AXIS_1), `h` [64, T],
`sel_hidden` [64, 8], `sel_prev` and `sel_next` [8, V], `tokens` [T] I32. Outputs: logits, candidates, unary,
packed. Checks: candidate sets equal the host's top-k of the meta run's logits; `unary[i, t]` is bitwise
`logits[candidates[i, t], t]`; the ids in `packed` are the candidates; against the reference run (logits as
a leaf) the lattice, keyed by (position, predecessor id, successor id), is bitwise equal when both runs list
the candidates in the same order and within 1e-5 relative otherwise.

`perf` in case 8 is the number section 3.1 lacks. Run it as is and with `GGML_CUDA_P2P=1` in the environment
(`ggml-cuda.cu:386-399` enables peer access), and report both.

Run once with `GGML_META_DEBUG=1` and a log callback that prints debug lines, and keep the output: it shows
the gather device, the bytes, and that case 5's second node is an alias while case 6's is not.

Pass: every case in every share setting, on `--cpu 2` and `--cpu 3` if that mode runs, and on the two 3090s.

### 9.2 What T1's timings decide

Let `d` be case 8's difference at T = 5 (one stream, block 4) and T = 10 (two streams). If `d` is under 3 %
of the drafting step measured in 9.5, the design stands as built. If not: first the peer-access figure
(operator's call, see section 10), then section 11.

### 9.3 T2: the binding's gates for the new bundle

From `configs/reference.yaml:994-1009`, with `<wt>` = the worktree:

    cmake --build <wt>/build --target llama-perplexity llama-completion
    cd /home/lah-rb/Repos/ouroboros/llmvp
    .venv/bin/python llmvp.py --ppl-gate --bundle fork-b11372-gather
    .venv/bin/python llmvp.py --stream-gate --model-set none --bundle fork-b11372-gather --split tensor \
        --model /home/lah-rb/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-IQ4_XS.gguf
    .venv/bin/python ../dev/llama_bindings/neutrality.py --bundle fork-b11372-gather
    .venv/bin/python llmvp.py --parity --config muse-glimmer-30b-cuda --no-judge \
        --bundle fork-b11372-gather --against-bundle fork-b11372

The parity gate reads the two manifests' tree commits; the new bundle's commit differs, so it applies its
functional rule. Hold it to the stricter one by hand: muse-glimmer-30b-cuda is a tensor-split config with a
DFlash drafter and no gathered node, so by 4.7 **every sequential scenario's text must be byte-identical** to
fork-b11372's. A difference there is a bug in the patch, whatever the gate prints.

### 9.4 T3: the drafter end to end

The variant under test, a new file beside the config it extends (the base file is serving tonight; do not
edit it):

    # configs/qwen3.8-27b/qwen3.8-27b-cuda-tensor.yaml
    extends: qwen3.8-27b-cuda
    model:
      name: "qwen3.8-27b-cuda-tensor"
      split_mode: tensor
      ouro_bundle: fork-b11372-gather
      # speculative_scheme: from 9.5; until then the base's [4, 4]
    knowledge:
      tokens_bin: "./data/qwen3.8-27b-cuda-tensor.tokens.bin"

Run `.venv/bin/python llmvp.py --check-configs` after adding it.

1. It drafts. Boot the variant and ask a few prompts. Pass: no abort, the drafter stays enabled, the
   engine's counters show drafts accepted at a rate like the layer split's (71 % of first drafts,
   `~/tmp/qwen38_cuda_20261220/draft_scheme/scheme.md`), no drafter failures.
2. Determinism with the drafter:
   `llmvp.py --parity --config qwen3.8-27b-cuda-tensor --bundle fork-b11372-gather --no-judge`
   (the bundle against itself: the gate demands byte-identical texts).
3. With against without. The same scenarios, near-greedy (parity runs at temperature 1e-6 with a fixed
   seed, `onboarding/parity.py:12`, :485), once on the variant and once on the same config without a
   drafter: `--parity --only` twice, the second with a variant that leaves `speculative_type` out (or
   parity's `--set`; read its syntax in `parity.py`, I did not). Compare the sequential scenarios' texts.
   Accept: identical; or, for each first difference, the two tokens are a near tie in the target's logits
   and the rate of such differences is no higher than the same comparison gives for the layer-split config
   on bundle fork-b11372. Run that layer-split comparison too: without it there is no baseline, and I found
   no record of one.
4. Optional, independent of LLMVP: upstream's own loop. Build `llama-speculative-simple`
   (`examples/speculative-simple`, needs `-DLLAMA_BUILD_EXAMPLES=ON`) in the worktree and run it with
   `-m <target> -md <drafter> --spec-type dflash -sm tensor -ngl 99 --temp 0` against `llama-completion`
   without a drafter. It drives the drafter with outputs off and an unmasked lattice
   (`common/speculative.cpp:1121`, :1268), a second user of the patch.

LLMVP's driver needs no change. It loads the drafter with the target's placement
(`speculative_dflash.py:212-216`), builds equal blocks for a selector drafter (:717-741) and reads the
lattice from the nextn slot (:750-758); nothing in it or in `inference/batched_engine.py` names a split
mode. muse-glimmer-30b-cuda already runs a DFlash drafter under tensor split through the same code.

### 9.5 T4: speed

    .venv/bin/python llmvp.py --draft-scheme qwen3.8-27b-cuda-tensor --streams 1,2 --blocks 0,1,2,3,4 \
        --out /mnt/rockolmo2/dflash2_tsplit/draft_scheme_tensor_gather

Against, from ROOT_CAUSE.md and the 2026-12-20 records (tokens a second, one asker / two askers, end to end):

| | One | Two |
|---|---|---|
| layer split, plain | 47.4 | 71.6 |
| layer split, drafter [4, 4] | 67.0 | 89.7 |
| tensor split, plain | 65.6 | 96.1 |
| tensor split, drafter | to measure; about 90 was the guess | to measure |

Pass: the chosen scheme beats tensor split standing down by the tool's 3 % margin at one stream, and the
end-to-end figure beats tensor split plain. Report the gather's share (9.2) beside it. If the drafter does
not pay at two streams, the scheme says so (`[4]`, or a smaller second block); that is a result, not a
failure of the fix.


## 10. Risks, and what the code did not settle

1. **The copy's cost is assumed, not measured** (3.1). It decides only whether section 11 is needed.
2. **Peer access.** `GGML_CUDA_P2P=1` would send the copy over NVLink directly. LLMVP has never set it; this
   rig has an Xid 74 (NVLink) history. Measure it in the standalone test; setting it for a served config is
   the operator's decision (`ouro_env` in the config is where it would go, `reference.yaml:1028`).
3. **The meta backend on CPU devices** (9.1) is untested by anyone I could find. If it does not run, tonight
   has no GPU-free test and three devices are never exercised: the CONCAT chain for more than two devices is
   then written but unrun. Say so in the report; do not claim it.
4. **Scratch memory and the stream order.** A gather's copy is queued on the *sending* device's stream and
   writes the gather device's scratch memory. Two gathers of one graph never share memory (each has its own
   region). Across two computes of the same context the design relies on what the AllReduce scratch buffers
   rely on today: the earlier compute has been read back, hence synchronised, before the next one starts.
5. **Grow-only memory on the gather device**: 1.5 x rows x 993,280 bytes (7.4 MB at 5 rows, 191 MB at 128).
   LLMVP's governor does not know about it. Irrelevant at two seats; state it if the scheme ever goes wide.
6. **CUDA graphs.** The gathered node runs as a one-node graph and the CONCAT as another. One-node helper
   graphs are what the AllReduce fallback submits already, but TOP_K through CUB's sort inside one is new
   here. The kernel checks for stream capture itself (`argsort.cu`, `is_capturing`); if anything misbehaves,
   `GGML_CUDA_DISABLE_GRAPHS` in the environment is the first experiment.
7. **A norm of a row-split tensor now returns MIRRORED** instead of asserting. Whether the graph around it
   accepts a mirrored activation is that graph's business; no model here does this.
8. **Mirrors computed separately elsewhere.** A TOP_K or ARGSORT on a source that is *already* MIRRORED runs
   on every device independently, today and after this change. Where the kernel has no order (the newer
   trees) the copies can disagree. Not introduced here, not fixed here.
9. **The b11372 subgraph-object issue** of section 7.
10. **Byte-identity with and without the drafter** may not hold exactly for reasons outside this change (5);
    9.4 step 3 sets the bar and needs its layer-split baseline.
11. **Not read**: `parity.py`'s `--set` syntax and record layout; how LLMVP surfaces `GGML_LOG_DEBUG` lines;
    whether `-DLLAMA_BUILD_TESTS=ON` configures cleanly with the builder's other flags.
12. **Not covered**: DSpark and reduced-vocabulary drafters (2.3).


## 11. Later, only if measured: reduce before the gather

Not part of this build. Specified so that the measurement in 9.2 has somewhere to go.

The gather moves whole rows because the consumer is opaque to it. For TOP_K the devices can shrink their
slices first. In the same framework (a gathered node, one gather device, a broadcast), each device runs on its
own slice, as helper nodes:

- `a1 = TOP_K(slice, min(k, V_j))` (local ids), `a2 = GET_ROWS(slice as [1, V_j, T], a1)` (their values),
  `a3 = SCALE_BIAS(CAST_F32(a1), 1, offset_j)` (global ids as floats; exact below 2^24 entries);

the gather copies `a2` and `a3` (256 bytes a row for two devices), and the gather device runs

- `TOP_K(CONCAT(a2...), k)`, then `GET_ROWS(CONCAT(a3...), that)` and a cast back to I32 into the node.

GET_ROWS from the split logits then needs its own reduction, or it brings the whole rows back: each device
pads its slice with a zero row at each end, clamps `index - offset_j + 1` into that range, looks up, and the
results are summed exactly on the gather device (value plus zeros).

Costs to weigh then: about 25 helper nodes and eight op kinds that every simple backend must support (CUDA
lists all of them, `ggml-cuda.cu:5375-5690`); the result is the same *set* as one device's but not the same
kernel output; the other per-row ops keep the whole-row gather. A possible gain beyond the link: each card
would sort half the vocabulary, in parallel, where one card sorts all of it today.

Two cheaper levers come first:

- peer access for the copy (risk 2);
- LLMVP's unused read of the drafter's logits (section 1, point 5): for a selector drafter, draft rows need
  not be outputs if the nextn slot is read unmasked, as upstream does. That removes a host copy twice the
  size of the gather, on layer split as well. It is an LLMVP change with its own check (the comment at
  `speculative_dflash.py:729-736` records why every row became an output for the first kind of drafter; this
  tree's DFlash graph has no step that drops non-output rows, but verify on the bundle before relying on it).


## 12. Suggested split of the work

1. **The patch** (4.1 to 4.6) on the worktree of section 8; `git apply --check` against the two newer trees.
2. **The test** (9.1), written against the public API in parallel with 1; then T0 on `--cpu 2` and `--cpu 3`.
3. **The rig**, when the cards are free: T1 with its timings, the bundle, T2, the variant, T3, T4, and the
   comparison table of 9.5 filled in.

Report back: the two patches, the test's output per device set, the timings of case 8 with and without peer
access, the gates' results, the with-against-without comparison and its layer-split baseline, the scheme and
its figures, and anything in section 10 that turned out differently.
