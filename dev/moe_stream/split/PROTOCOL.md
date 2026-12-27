# The split protocol, version 2 (shape B: a member evaluates the experts it holds)

The wire between the rig and a member machine for the split streamed model of
`/home/lah-rb/tmp/rig_mac_split_20261222/PLAN.md` (sections 1, 5.B, 6, 7 and the
operator's answers in its second section 14). Once a MoE layer, the rig sends the layer's
input with the ids and weights of the chosen experts the member holds, and the member
returns their weighted sum.

- **This document is the specification.** `llmvp/inference/split_wire.py` is its Python
  implementation (the codec, framed I/O with deadlines, the client's handshake and session,
  the member's handshake checks), pinned by `llmvp/tests/test_split_wire.py`. The streaming
  tree's client (work package P6) and the Metal member (P5) implement this document in C++;
  the boot preflight and `--split-check` (`llmvp/inference/split_link.py`, P7) use the
  Python module.
- **The CPU mock** (this folder) speaks it on both ends; its results are rung 2a's, in
  `/home/lah-rb/tmp/rig_mac_split_20261222/rung2a/`.

## 1. Roles and the connection

- **The client** is the rig: the loader's client thread in a run, the Python preflight at
  boot. **The member** is the machine that holds experts.
- **One TCP connection a member**, `TCP_NODELAY` on both ends. The client speaks first
  (HELLO); every later request is the client's, and the member only answers.
- **One request in flight.** The client sends the next request only after the reply to the
  last one. (The sequence number would allow pipelining later without a format change.)
- **The member's one piece of session state is which experts it holds** (section 5b), and it
  does not outlive the connection: a member puts the placement's experts back before it says
  READY again. Every other request is self-contained, and every connection starts with a full
  handshake.
- **One client at a time.** While a connection is attached, a member answers any other
  HELLO with REFUSE `BUSY` (after the identity checks).
- **Who opens the TCP connection does not change the protocol**: once the connection
  exists, the client sends HELLO. The member dials the rig (the operator, 2026-12-22:
  section 10).
- **Every member holds its own copy of the weights.** Nothing large crosses the wire;
  the handshake proves both sides hold the same model and placement.

## 2. Framing

Every integer and float on the wire is **little-endian**; floats are IEEE-754 binary32.
Both machines are little-endian, and the arrays travel in host order without conversion
(`split_wire.py` refuses to load on a big-endian host).

Every frame is a 16-byte header and a body:

| offset | type | field | rule |
|---|---|---|---|
| 0 | 4 bytes | magic | `"OSPL"` (`4F 53 50 4C`) |
| 4 | u8 | type | section 3 |
| 5 | u8 | flags | 0 |
| 6 | u16 | reserved | 0 |
| 8 | u32 | seq | below |
| 12 | u32 | body length | bytes after the header |

- **seq.** The client numbers its frames 1, 2, 3 … (HELLO is 1), wrapping from 2^32−1 back
  to 1. A reply carries the seq of the request it answers. **Seq 0** marks a frame that
  answers nothing: an ERROR the member sends between requests (it is stopping).
- **Length bounds.** A receiver knows the largest body it may get next and refuses a larger
  header before reading the body: 4,096 bytes for HELLO, READY, REFUSE and ERROR (which may come
  in place of any reply, a PONG included); for EVAL and
  RESULT, the sizes of section 5 at the `max_rows` agreed in the handshake; 0 for PING,
  PONG, STATS and BYE. A bad magic, nonzero flags or reserved, an unknown type or a length
  over the bound is a protocol violation; the connection ends.
- **Text fields** (ids, reasons, messages) are a u16 byte count then that many UTF-8 bytes,
  at most 1,024. A body must end exactly at its last field.
- **What never changes between versions:** the header, the first field of HELLO (its
  version, a u16 at body offset 0) and the whole REFUSE body. So a member of any version
  reads a HELLO's version, and refuses another version by name in a REFUSE the client can
  read.
- **Versions.** This is version 2 (version 1 had no SWAP, section 5b). Any change to a layout, a type, a code or a rule here is
  a new version; there is no negotiation and no compatibility code. Both ends must state
  the same version (the operator's rule).

## 3. Message types

| type | name | from | body | answered by |
|---|---|---|---|---|
| `0x01` | HELLO | client | section 4 | READY or REFUSE (or ERROR) |
| `0x02` | READY | member | section 4 | |
| `0x03` | REFUSE | member | section 4; the member then closes | |
| `0x10` | EVAL | client | section 5 | RESULT (or ERROR) |
| `0x11` | RESULT | member | section 5 | |
| `0x12` | SWAP | client | section 5b | SWAPPED (or ERROR) |
| `0x13` | SWAPPED | member | section 5b | |
| `0x20` | PING | client | empty | PONG |
| `0x21` | PONG | member | empty | |
| `0x30` | STATS | client | empty | STATS_REPLY |
| `0x31` | STATS_REPLY | member | a UTF-8 JSON object: the member's counters (section 8) | |
| `0x3E` | ERROR | member | u16 code, text message; the member then closes | |
| `0x3F` | BYE | client | empty; the member closes (that close is the answer) | |

Types `0x40`–`0x4F` are kept for shape A (the member as a byte source, `mode` 2) and are
not defined in version 2.

**ERROR codes.** Every ERROR ends the connection.

| code | name | meaning |
|---|---|---|
| 1 | BAD_FRAME | a header or body the protocol does not allow |
| 2 | BAD_SEQUENCE | a frame out of order: a request before HELLO, a second HELLO |
| 3 | BAD_REQUEST | an EVAL out of bounds: layer, k, n_rows, a body length that does not match them, an id below −1 or asked twice in a row; a SWAP out of bounds |
| 4 | NOT_PLACED | an EVAL asks for an expert this member does not hold; a SWAP gives up one it does not hold, names one it does, or one that is not in the member's file |
| 5 | INTERNAL | the member's own computation failed |
| 6 | STOPPING | the member is shutting down (sent with the seq of the request it answers, or 0) |

## 4. The handshake

The client sends HELLO; the member answers READY only when every placed expert is
resident, or REFUSE naming the first check that failed.

**HELLO** (108 bytes, then one text field):

| offset | type | field |
|---|---|---|
| 0 | u16 | protocol version (2) |
| 2 | u8 | mode: 1 = activations |
| 3 | u8 | act_dtype: 1 = f32 |
| 4 | u32 | n_embd |
| 8 | u16 | member_index: which entry of the placement this member is (0 while one member is all that is built) |
| 10 | u16 | k_max: the model's experts a token (`n_expert_used`) |
| 12 | u32 | max_rows: the most rows any EVAL on this connection will carry |
| 16 | u32 | deadline_ms (at least 100) |
| 20 | u32 | keepalive_ms (at least 1) |
| 24 | 20 bytes | tree_commit: the streaming tree's commit, raw SHA-1 |
| 44 | 32 bytes | model_fingerprint: raw SHA-256 |
| 76 | 32 bytes | placement_hash: raw SHA-256 |
| 108 | text | client_id, for the member's log |

The model fingerprint and the placement hash are defined where they are made (the
placement tool, P1, and the config work, P3); the protocol carries and compares them.

**READY** (24 bytes, then two text fields):

| offset | type | field |
|---|---|---|
| 0 | u16 | protocol version |
| 2 | u16 | reserved, 0 |
| 4 | u32 | n_embd |
| 8 | u32 | experts_resident |
| 12 | u32 | max_rows the member accepts (at least the HELLO's) |
| 16 | u64 | bytes_wired |
| 24 | text | build_id |
| | text | device |

**REFUSE** (the same in every version): u16 check, then three text fields: `expected` (the
member's value), `got` (the HELLO's value), `reason`.

**The checks, in order; the first that fails is the refusal.**

| # | check | the member compares | values in the REFUSE |
|---|---|---|---|
| 2 | PROTOCOL_VERSION | the HELLO's first field with its own | both versions |
| 3 | MODE | mode 1 and act_dtype 1 | both |
| 4 | TREE_COMMIT | streaming-tree commit | both, hex |
| 5 | MODEL_FINGERPRINT | model fingerprint | both, hex |
| 6 | PLACEMENT_HASH | placement hash | both, hex |
| 7 | MEMBER_INDEX | the placement entry it holds | both |
| 8 | GEOMETRY | n_embd and k_max equal; max_rows within its own | both |
| 9 | NOT_READY | still loading, reading the placement back, or its budget check failed. LLMVP's boot asks again for 30 s; the loader refuses at once | the reason |
| 10 | BUSY | another client is attached | which one |

**The client's own checks:**

| check | when |
|---|---|
| 1 MEMBER_ABSENT | no connection, or no READY / REFUSE inside the deadline (a member that accepts and never answers is absent) |
| NOT_READY | READY counts other experts resident than the placement gives this member |
| a protocol violation | READY contradicts the HELLO (version, n_embd, a max_rows below the HELLO's) |

The deadline covers the whole handshake: from the start of the connect (or, when the
member dials, from the accept) to the last byte of the answer. MEMBER_ABSENT never travels
in a REFUSE.

## 5. EVAL and RESULT

**EVAL** (8 bytes, then three arrays):

| body offset | type | field |
|---|---|---|
| 0 | u16 | layer: the model's own layer index |
| 2 | u16 | k: pairs a row (1 … k_max) |
| 4 | u32 | n_rows (1 … max_rows) |
| 8 | i32[n_rows × k] | ids, row-major; −1 = not asked |
| 8 + 4·n_rows·k | f32[n_rows × k] | weights, the same shape |
| 8 + 8·n_rows·k | f32[n_rows × n_embd] | x: each row's layer input |

**RESULT** (12 bytes, then one array):

| body offset | type | field |
|---|---|---|
| 0 | u16 | layer (the EVAL's) |
| 2 | u16 | reserved, 0 |
| 4 | u32 | n_rows (the EVAL's) |
| 8 | u32 | compute_us: the member's time from the EVAL's last byte received to the RESULT's first byte sent |
| 12 | f32[n_rows × n_embd] | y |

- **What the member computes:** for each row r, `y[r] = Σ weights[r][j] · expert_{ids[r][j]}(x[r])`
  over the pairs with `ids[r][j] ≥ 0`, with the model's own expert FFN (gate and up, the
  activation, down). A pair with id −1 is ignored, its weight included. A row with no
  asked pair is zeros.
- **Ids are the model's global expert ids** for that layer; every asked id must be one the
  member's placement entry holds for that layer (else NOT_PLACED), and no id appears twice
  in a row.
- **What a row is** is the client's business: one stream's token in decode, one token of a
  prompt wave, a micro-batch's streams together. The member never decides which experts
  run, and does not know which row is which stream.
- **A layer the member is asked nothing for sends no EVAL.** The client may also leave out
  rows that ask nothing.
- **Arithmetic order** is the member build's, fixed for a build, so two runs are identical;
  rung 2b gates it bit for bit against the member's own llama.cpp run.
- **Where it joins** on the rig: one add to the layer's MoE output after the layer's own
  sum (`build_moe_ffn`, `ffn_moe_out_split`); not the protocol's concern.

**Sizes for MiMo-V2.6-Pro** (n_embd **6,144**, k 8; frame = header + body). The plan's
"16 KB a token (4,096 floats)" is low: rung 1's placement and trace give n_embd 6,144, so a
row is 24 KB each way.

| case | rows | EVAL frame | RESULT frame | at the LAN's 294 MB/s (rung 0), each way |
|---|---|---|---|---|
| one stream decoding | 1 | 24,664 B | 24,604 B | 0.08 ms of wire; rung 0's 16 KiB round trip was 0.45 ms p50, 0.64 ms p99 |
| a micro-batch of 12 streams | 12 | 295,704 B | 294,940 B | about 1.0 ms |
| a 512-token prompt wave | 512 | 12,615,704 B | 12,582,940 B | about 43 ms (rung 0's 8 MiB exchange took 57.5 ms in all) |

A MiMo token asks at most the 69 MoE layers (1–69), so at most 1.70 MB each way a token on
one stream; rung 1c's trace asks 68 of them a token on average, with 4.55 asked pairs a
request. The body length is a u32, so a frame carries up to 4 GiB: Kimi's n_embd of 7,168
at 512 rows is 14.7 MB. Activations in f16 would be a new `act_dtype` (and, as every change
is, a new version); the layouts already scale by `n_rows` and the element size.

Alignment: the header is 16 bytes, so in the frame `ids` start at offset 24, `x` at
`24 + 8·n_rows·k` (8-aligned) and `y` at 28 (4-aligned). A receiver that needs wider
alignment receives the body into a buffer placed for it.

## 5b. SWAP and SWAPPED: the member's experts change

The client may exchange experts of a layer while a connection lasts (the config's
`moe_stream_split_follow`; `FOLLOW.md`). Which ones, and when, is the client's business.

**SWAP** (8 bytes, then 8 bytes an expert):

| body offset | type | field |
|---|---|---|
| 0 | u32 | n: 0 … 4,096. 0 only asks what is still to be read |
| 4 | u32 | wait_ms: the member answers when nothing is left to read, or after so long; at most half the deadline |
| 8 + 8i | u16 | layer |
| | u16 | out: an expert the member holds in it |
| | u16 | in: one it does not |
| | u16 | 0 |

**SWAPPED** (16 bytes):

| body offset | type | field |
|---|---|---|
| 0 | u32 | pending: experts named and not read yet |
| 4 | u32 | reserved, 0 |
| 8 | u64 | read_us: the member's reading on this connection |

- **`out` may not be asked for from the SWAP on, `in` only after a SWAPPED that says 0 pending.** An
  EVAL that asks earlier is NOT_PLACED, so a client that lost count fails loudly.
- The member reads `in` into the memory of `out`: it needs none to spare, and a layer's count
  never changes. Evaluations go on while it reads, and what they answer does not change.
- Every swap of a frame is checked before the first is made. An expert named by an earlier SWAP and
  still being read can be neither given up nor named again.
- A SWAP is an exchange like any other: answered inside the deadline, one in flight. The client bounds
  the reads together (120 s) by asking again.
- **When the connection ends**, however it ends, the member closes it and dials again at once, and
  reads the placement's experts back meanwhile (MiMo: 2,090 experts in 6.2 s after 384 tokens). A HELLO
  that comes before the last is in is refused NOT_READY: READY always means the placement.

## 6. Timing: slow is slow, lost is loud

**The deadline** (`moe_stream_split_deadline_ms`, default 2,000, at least 100; stated in
HELLO) is a liveness bound, not a performance one: there is no fallback, so a slower reply
costs only time.

| event | rule | the client's verdict |
|---|---|---|
| the connect, then HELLO to READY / REFUSE | all inside one deadline | MEMBER_ABSENT past it |
| an exchange (EVAL, PING, STATS) | from its first byte sent to the reply's last byte received | **inside the deadline: a reply, however late.** Past it: the member is lost (`timeout`) |
| a send that cannot finish (the member stopped reading) | the same deadline | lost (`timeout`) |
| the connection closes or resets, at any point | at once | lost (`closed`); "mid-frame" says how much had come |
| ERROR STOPPING | at once | lost (`stopped`) |
| a malformed frame, a wrong seq or type, any other ERROR | at once | a protocol violation |
| idle for `keepalive_ms` (default 1,000) | the client sends PING; the PONG is due inside the deadline | as an exchange |

- **How fast a loss is known.** A killed member process: as soon as the kernel delivers its
  close (milliseconds; section 9). A frozen member or a pulled cable, with a request in
  flight: at the deadline exactly. The same while idle: within keepalive + deadline (3 s at
  the defaults), before the next request needs the member.
- **Slow replies are counted**, not refused: `near_deadline` counts replies that took more
  than half the deadline, the round-trip histogram records all of them.
- **The member's side.** A connection silent for longer than `deadline + 2 × keepalive`
  (4 s at the defaults) is dropped and logged; it frees the member for a restarted rig after
  a pulled cable. The member's own sends are bounded by the deadline.
- **After a loss the client is parked** (the operator, 2026-12-22: "Start simple with the
  park"). The session refuses every later call at once with the same failure; it does not
  reconnect, retry, resend or evaluate anything locally in the member's place.
- **Re-attaching is kept apart from the wire.** Every connection starts with HELLO on the
  placement's experts, so an automatic re-attach later needs nothing new on the
  wire: only a caller that calls `attach()` again at an idle boundary. In
  `split_wire.py` the parked session is terminal and `attach()` is the only way back.

## 7. The failure surface and what LLMVP makes of it

| failure | where | Python (`split_wire`) | the tree (P6) | ouro_llama | the engine (P7) | health |
|---|---|---|---|---|---|---|
| a refusal | boot preflight, and the loader's own handshake at load | `SplitRefused`, `.check` naming it, `.expected`, `.got`, `.reason` | the model load fails with the check's name | a load error | boot refused, naming the member and the check, before the model loads | no server |
| a lost member | in a run | `MemberLost`, `.kind` (`timeout` / `closed` / `stopped`), `.during`, `.elapsed_ms` | marks the member lost and fails the graph compute; `llama_decode` rolls the batch back and returns −4, `LLAMA_DECODE_MEMBER_LOST`, as does every later call | `DecodeError` with that code | every stream in flight fails `RetriableEngineError` (code RETRIABLE); the engine **parks** without rebuilding; new requests are refused RETRIABLE at once | `serving: false`; `engine_fatal` naming the member, kind and detail |
| a protocol violation | in a run | `ProtocolViolation`, `.code`, `.from_member` | the same path as a lost member | the same | the same | the same, with the violation |

- **The park has its own branch** in the engine (`_park_member_lost`,
  `inference/batched_engine.py`): nothing is rebuilt (the context is not what failed), and the
  loss does not count toward the unhealed failures that stop the process. An idle engine asks
  the loader once a second whether the member is lost.
- **No new error code reaches clients:** RETRIABLE already means "the server could not serve
  the request now", and health carries why.

## 8. What both ends count and log

**The client** (the loader's split counters; P7's health block shows them):

| counter | meaning |
|---|---|
| requests, rows | EVALs answered; rows they carried |
| pairs | asked (row, expert) pairs: the experts served remotely |
| layers without an exchange | layer visits that asked the member nothing |
| bytes up, bytes down | frame bytes each way |
| t_remote p50 / p99 / p99.9 / max | each exchange from its first byte sent to the reply's last byte received |
| member compute p50 / p99 | from RESULT `compute_us`; t_remote minus it is the wire and both ends' framing |
| near_deadline | replies that took more than half the deadline |
| pings | keepalives sent |
| state | ready, or lost (kind, during, elapsed, detail), or violation |

It logs one line at attach (member, READY's fields, handshake time), one at a refusal (check,
both values, reason), one at a loss (kind, during, elapsed, detail) and one at close (the
counters); never one a request. A C++ client keeps a fixed histogram (log-spaced buckets
fine enough to read p99 within about 5 %), not samples.

**The member:** connections, handshakes answered READY, refusals by check, requests, rows,
pairs, compute time p50 / p99 / max, bytes in and out, errors by code, connections dropped
for silence. It logs accept (or dial), READY (client id, deadline, keepalive, max_rows),
REFUSE (check, both values, reason), each close and its reason (BYE, EOF, silence, an
error), STOPPING, and its counters at exit. STATS_REPLY is the same counters as JSON.

## 9. Measured on the CPU mock (rung 2a)

The records are in `/home/lah-rb/tmp/rig_mac_split_20261222/rung2a/` (`RESULTS.md`). Python on
both ends; one row is MiMo's 24.6 KB each way; ms, p50 / p99.

| | loopback | LAN (rig to Mac) |
|---|---|---|
| the raw link, 16 KiB echo (rung 0) | 0.008 / 0.010 | 0.45 / 0.64 |
| a null exchange (the member answers zeros): t_remote | 0.040 / 0.055 | 0.785 / 1.045 |
| of which the mock member's request validation | 0.020 / 0.033 | 0.162 / 0.369 |
| the trace (real asks): t_remote minus the member's time | 0.097 / 0.201 | 0.545 / 0.780 |
| the codec alone, both ends, in process | 0.005 | |

- **The framing budget** (the plan's 0.05 ms in t_remote = R + 0.05 ms + c(n)): the codec is
  5 µs in Python, and the mock's whole protocol cost above the raw loopback link is about
  0.03 ms, of which 0.02 ms is its numpy request validation. A C++ client and member fit the
  budget with room.
- **R on the LAN at MiMo's size** is 0.55–0.60 ms p50 and 0.75–0.78 ms p99.
- **Multi-row frames cost what the wire says:** a 512-row wave's wire time on the LAN was 86 ms,
  exactly 2 × 12.6 MB at 294 MB/s.

## 10. The member dials the rig

**The operator, 2026-12-22:** "The secondary side dials seems like a good fit." The rig listens
on its address of the link and the member connects to it, from its own configured address, on
the interface that has that address. There is no other direction in the member server.

- **The member keeps dialling**, every 100 ms, whenever no rig holds it: before a rig is up, and
  after each connection ends. A boot makes two connections (the preflight's, then the loader's),
  and a rig restarted after a loss finds the experts still in memory (they take 15 s to load).
  This is not a re-attach: a lost link parks the rig's engine until an operator restarts it.
- **MEMBER_ABSENT is "no member dialled in within the deadline".** A member that is still loading
  dials too, and answers NOT_READY.
- **What the rig does** (`llama-moe-split.cpp`, `split_link.py`): it listens before its deadline
  starts, closes a connection from any address but the member's configured one and waits on, and
  closes the listener once the member is in. The handshake has a deadline of its own, from the
  accept.
- **Two config fields name the link's two ends** (the shape approved by the operator,
  2026-12-22): `moe_stream_split_listen`, `<address>:<port>`, is where the rig listens and what the
  member dials; a `moe_stream_split_members` entry is the address a member connects FROM, without
  a port. The tree's own option is the older `<member's address>:<port listened on here>`, which
  LLMVP writes from the two. The tree binds the rig's address on the way to the member (the
  routing table's answer), never every interface, so the preflight refuses a listen address that
  is not that one.
- **A boot takes the member twice: the preflight, then the loader.** The preflight ends its
  session with BYE and waits for the member's close; its listener is gone by then. The loader
  then listens on the same address and port and shakes hands again. **So a member without a
  connection must dial again, for as long as it runs, and at least a few times a deadline**
  (between the two the kernel refuses it at once; the loader waits one deadline). A member that
  exits after BYE, or backs off past the deadline, is MEMBER_ABSENT to the loader.

What rung 0 and rung 2b met on the Mac:

1. **The application firewall** filters inbound connections only, so a member that dials needs no
   entry in it and raises no dialog.
2. **Local Network privacy** is separate from the firewall and does apply to dialling. A process
   started over SSH may use the link while that session lives; after it ends every connect fails
   at once with "No route to host". A launchd job (`member_agent.py`) depends on no session but
   needs one grant on the Mac's screen (System Settings, Privacy & Security, Local Network);
   without it, it fails the same way.
3. **The route:** the Mac's unscoped route to the rig can be Wi-Fi, so the member scopes its socket
   to its address's interface (`IP_BOUND_IF`).

## 11. The CPU mock

| file | what |
|---|---|
| `mock_model.py` | rung 1's placement (P1's `moe-split-placement/1` file: its hash and model fingerprint are what the handshake compares) and its request trace (P1's `trace.bin`: every (token, layer) of the 1,112-token routing log, with the real asks, weights and layer inputs); synthetic rows for the multi-row cases the trace has none of; and the experts the member computes: SwiGLU FFNs at n_embd 6,144 with a small hidden size over a pool of a few dozen matrices, each (layer, expert) with its own bias, so a wrong id shows |
| `mock_member.py` | the member: listens (`--port`) or dials the rig (`--dial`); computes with numpy, or answers zeros (`--compute none`); detaches with a pid file; fault switches below |
| `mock_client.py` | the client: connects (`--member`) or accepts the member's dial (`--listen`); replays the trace (one row) or synthetic rows (`--rows`) layer by layer, checks every RESULT against its own evaluation; records one JSON |
| `rung2a.py` | the scenarios, on loopback or the LAN (the Mac through `mac.sh`), and the codec's cost in process |
| `mock_experts.py` | a gate model's real experts for the member (`mock_member.py --experts`): the placement's, dequantised to float32 |
| `rung3.py`, `rung3_driver.cpp` | rung 3: the streaming tree's own client against the mock, end to end on a gate model |
| `rung3_real.py`, `fault_models.py` | rung 3 with the real member; a member's model file with a fault in it |
| `rung4.py`, `PREDICTION_RUNG4.md` | the first window on the rig's cards, and the lean stage |
| `load_wire.py` | loads `llmvp/inference/split_wire.py` by path (beside the scripts on the Mac) |

**The real member** is the streaming tree's `tools/split-member` (both sides are one
tree, branch `split`; its diff against 66c7a780f is `stream_split_66c7a780f.patch` here). Rung 2b's tools beside the mock:

| file | what |
|---|---|
| `mock_client.py --reference` | compares a real member's replies, bit for bit, with what its machine's own llama.cpp makes of the same trace (the tree's `split-reference`) |
| `member_refusals.py` | one connection a case: every handshake refusal by name, every request error by its code, then a good session |
| `member_agent.py` | runs the member under the Mac user's launchd |
| `wire_vectors.py`, `wire_vectors.txt` | whole frames from `split_wire.py`, which the C++ codec is held to byte for byte |

**Faults on the member:** `--fault wrong-version | wrong-commit | wrong-fingerprint |
wrong-placement | not-ready | mute`; `--drop-at N` (close on EVAL N), `--stall-at N` /
`--stall-every K` with `--stall-ms S`, `--truncate-at N` (half of RESULT N, then close),
`--hang-at N` (half of RESULT N, then nothing, the connection open),
`--corrupt-at N` (bad magic), `--error-at N` (ERROR INTERNAL). SIGSTOP stands in for a pulled
cable, SIGKILL for a crash, SIGTERM for a stop.

```
cd dev/moe_stream/split
python rung2a.py loopback --records <dir>
python rung2a.py lan --records <dir> --mac-sh <path to mac.sh>
python rung2a.py codec --records <dir>
```

The placement and the trace default to rung 1's files (`--placement`, `--trace`).
On the Mac the runner copies the wire module, the mock and the placement to
`~/tmp/rig_mac_split_20261222/p2/` and runs the member with that folder's own venv (Python
3.12, numpy from uv's cache). It never touches the Mac's checkout.
