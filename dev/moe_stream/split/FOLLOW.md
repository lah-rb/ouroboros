# The member's set follows the session: the contract between the tree and LLMVP (2026-12-22)

A split's member starts each session with the placement's experts, and the set then moves with the text the sequence decodes, by swaps inside a layer. It is the default of a split since 2026-12-23
(the operator: "merge it, unless you see a reason to keep it off I would default to it being on"; built on 2026-12-22, off by default until the cards had read it). `moe_stream_split_follow: false` keeps the placement's set.
What it is worth on the cards (`RESULTS.md`): +3 to +12 % tok/s exact, +5 and +8 % under a favoured lean of 0.5, with no cost in perplexity the texts could show.

A name that changes is changed here first.

## The rules

- **The set is state of a sequence.** A sequence starts from the placement when it is decoded from position 0, when it was never seen, or when the engine says so (`ouro_split_follow_start`). After that the set is a function of the
  tokens decoded in that sequence, and of nothing else: no clock and no arrival time decides anything. So a fresh process, or a fresh session, repeats bit for bit.
- **Every 16 one-token passes** the rig (a) waits for the member's word that it has read the last swaps, (b) starts to ask for those experts, (c) names the next swaps and stops asking for the experts they replace. The member reads each new
  expert into the slot of the one it replaces, so it needs no spare memory.
- **Another sequence's turn** first puts the member's slots to what that sequence holds, waiting for the reads. That is exact and slow, which is why a config with more than one stream at a time is refused.
- **A sequence that is read again from position 0 starts again from the placement,** whoever reads it: a session whose seat has to re-read an unpinned head loses its set, with no call from the engine. That is intended: the set stays a
  function of what the sequence decoded. It counts under `starts`.
- **A rewind of the KV cache does not rewind the set.** The routing stays exact; the sums may round otherwise than in the first run, so bit-identity is not promised after one. Rewinds are counted.
- A prompt read in micro-batches of more than one token runs on the rig alone, as without this, and does not move the set.
- The prompt does not warm the set: in the replay that gained nothing over commits every 16 tokens.

## The config field

`model.moe_stream_split_follow`: optional. Unset, a split with `moe_stream_split: activations` follows; `false` is the fixed set, for baselines, gates, and a split that lacks one of these, each refused by name:

| needs | why |
|---|---|
| `model.moe_stream_split: activations` | it moves that split's set |
| `resources.max_concurrent_requests: 1` | the set is one sequence's; two streams would take turns and wait for reads at every token |
| a placement file with a `follow` table | the scores the choice starts from |
| a bundle with the capability `moe_split_follow` | the tree's side |

## The placement file

`moe-split-placement/1` gains one optional top-level key, **outside the placement's hash** (the member does not read it):

    "follow": {"misses": {"<layer>": [n_expert numbers]}}

one number an expert, its card misses a token averaged over the ranked texts, six decimals; every layer the member holds experts of has its list. The rig reports a sha256 of the table in health.
`placement.py` and `rung1d.py` write it. A missing table, a missing layer or a list of another length is refused by name, by the tree and by the preflight.

And one that IS in the hash, for a member that runs from a member file (`llmvp.py --member-file`; 2026-12-26):

    "files": [{"member": 0, "experts": n, "bytes": n, "layers": {"<layer>": [expert ids]}}]

every expert in its file, the member's own set among them. The rig names swaps among these only (`llama_moe_follow`'s `in_file`), and the member answers NOT_PLACED to any other. A file of the set alone cannot follow: the preflight refuses it and names `false`.
`placement.py --file-mib` and `--with-file` write it.

## The shim (0.7.0)

| | |
|---|---|
| capability | `OURO_CAP_MOE_SPLIT_FOLLOW`, bit 17 |
| model option | `moe_stream_split_follow`, a switch: set with `ouro_params_set_bool` |
| function, exported only with the capability | `void ouro_split_follow_start(const ouro_model * m, int32_t seq_id)` |

**`ouro_split_follow_start`** is called when a seat is given to a NEW session, before its first decode there: the seat's KV is forked from a persona head, so the sequence does not begin at position 0 and the tree cannot tell it from the seat's last
session. It is not called for the next turn of a session on its seat, and not for a turn checkpoint's restore. It may be called from any thread, does no I/O, and is harmless without a split.

## Health

Inside the split block of the report, only when the field is on:

| `follow.` | |
|---|---|
| `every` | tokens a stretch (16) |
| `prior_sha256` | the follow table's hash |
| `sequence`, `tokens` | the sequence that ran last, its one-token passes |
| `moved_now` | experts the member holds for it that the placement does not give |
| `swaps`, `commits` | experts exchanged; stretches that named any |
| `starts`, `switches`, `rewinds` | sequences begun from the placement; turns that moved the slots to another sequence's set; rewinds seen |
| `wait_ms_total`, `wait_ms_max` | the decode waiting for the member's reads |
| `member_read_ms` | the member's time reading them |

## The wire

Protocol version 2: `SWAP` / `SWAPPED`, in `PROTOCOL.md`. A member puts the placement's experts back when a connection ends and dials meanwhile;
until they are in, a rig is refused NOT_READY, so READY always means the placement's set. After a long session MiMo's member reads for about 6 to 15 s. LLMVP's boot waits for a member that says
NOT_READY, up to 30 s (`READY_WAIT_S`, `inference/split_link.py`), so a server started again at once just starts later. The tree's own loader does not wait.
