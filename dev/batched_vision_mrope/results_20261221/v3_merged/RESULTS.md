# V3 on the merged vision code, the 3060 and the Mac (2026-12-21)

The new V3 gate (`dev/batched_vision_mrope/probe.py`, scenario `batched`; `llmvp/configs/reference.yaml`, "V3. GATE
IT") on `integrate-20261221c` at `391a5b68`: 4ac7e2fa + the Mac and 3060 config moves + the reader caps + the
private-path removal with the routing fix. The reference is the image answered ALONE on an idle engine at temperature
0, twice (it must repeat); then the same request beside a decoding text stream (`beside_text`) and beside a decoding
second image request (`beside_image`); each must equal the reference byte for byte. The probe's `neighbour` and
`session` scenarios (V3's last two bullets) ran too.

## How it ran

- Code: a bundle of `4ac7e2fa..391a5b68` fetched into a NEW detached worktree on each machine (3060
  `~/ouroboros-wt-v3remote`, Mac `~/tmp/vision_v3_remote/wt`), the main checkouts untouched; head caches
  (`llmvp/data/*.tokens.bin`) copied from the main checkouts. Binding bundles: the 3060's `fork-b11372`, the Mac's
  `fork-b12625` (each machine's `~/llmvp_backends/default`). The worktrees were removed after the run.
- 3060 (one RTX 3060 12 GB): `llmvp.service` (gemma-4-12b-3060) stopped for the window and restarted after;
  `ocr-layout.service` (288 MiB) resident as in production.
- Pages (real corpus pages, 160 dpi, from the 3060 seat bench's workloads): `doi_10.1016_j.microc.2019.03.077__p4`
  (a page with a table and figures) for the OCR models, with their production prompts ("OCR:" for paddle, as the
  earlier 3060 records; OvisOCR2's official page prompt for ovis); `doi_10.3390_min11010004__p1` (a title page) for
  the chat VL models, with "Transcribe the title, the authors and the abstract of this paper." The probe's defaults
  otherwise: 160 answer tokens, effort 0, temperature floors pinned to 0, the beside neighbours 1,024 tokens.
- One-seat configs ran with `--set resources.max_concurrent_requests=2 --set model.vision_batched_max_streams=2`
  (V3's text); paddle-ocr-vl-3060 (6 seats, 6 streams) and qwen3.8-27b-batched (16 seats, 3 streams) as committed.
- The Mac's keep family plans no spares: the session scenario ran in its own boot with `--force-spares`; the gate and
  the neighbour scenario ran without it (the production layout).

## V3 per config

| config (machine) | reference repeats alone | beside_text | beside_image | record |
|---|---|---|---|---|
| paddle-ocr-vl-3060 (3060) | yes | **differs** at char 239 (byte 250) of 322 | **differs** at char 239 | `3060/paddle_v3.json` |
| ovis-ocr2-3060 (3060) | yes | identical (the text neighbour, which repeated its prompt back, was decoding when the request started, at 25 tokens, and ended during it) | identical | `3060/ovis_v3.json` |
| qwen3.5-9b-3060-vl (3060) | yes | identical | identical | `3060/qwen35_v3.json` |
| gemma-4-12b-3060-vl (3060) | yes | **differs** at char 265 of 638 (`$^{1, \ast}$` -> `$^{1, \bullet}$`) | run 1 VOID (the neighbour, "Transcribe every cell of this table" on the title page, answered 11 tokens: "I did not find any bounding box detections for table."); run b, the neighbour on the table page: **differs** at char 265, the same answer as beside_text | `3060/gemma_v3.json`, `3060/gemma_v3_b.json` |
| qwen3.8-27b (Mac) | yes | identical | identical | `mac/q38_v3.json` |
| qwen3.8-27b-batched (Mac, drafter on) | yes | identical | identical | `mac/q38b_v3.json` |
| qwen3.8-27b-nothink (Mac) | yes | identical | identical | `mac/q38nt_v3.json` |
| qwen3.8-27b-vision (Mac) | yes | identical | identical | `mac/q38v_v3.json` |

Every vision request in the probe and diagnostic records was served by the batched engine (`handler`
"batched-engine"), the batched stats' `failed` 0, with no seq conflict, scrub, refusal, KV-pressure event, decode
failure or checkpoint-restore failure, and no watched log line.

Verdict as the check stands: **six configs pass; paddle-ocr-vl-3060 and gemma-4-12b-3060-vl fail** (an arm differs
from the reference byte for byte). The check was not changed. Where the arms differ, the cause is the cache layout,
below.

`gemma_v3_c` (a third gemma run with `--beside-question "Transcribe all the text on this page."`) produced no
verdict: that neighbour looped and the degeneration guard ended it (cycle period 2 x 12 after 652 tokens), and the
probe's `overlap` re-raises a neighbour's error, so the run ended there (`3060/gemma_v3_c.traceback.txt`).

## Where an arm differed: the cache layout, not a fault

`tools/diag.py` runs, in ONE boot through the probe's own helpers, the reference twice, the beside_text arm twice,
and arms that change WHERE the request lands with nothing decoding beside it:

- `held_<N>`: another seat takes N TEXT cells (the probe's install_text_only reading; no image anywhere), then holds
  them idle; the request then runs ALONE in time. Its positions are its own (positions are per sequence); only the
  cells it is given and the cells around them change.
- `empty_seats_<k>`: k other seats taken and held with no cells of their own: the request is given another sequence
  but the same free cells.
- `beside_other_image`: beside a decoding image request on the OTHER page (cross-talk would show its content).
- a text-only control: a text completion alone twice, beside the text neighbour, and beside held cells.

Every answer below is identified by the first 12 hex digits of its SHA-256.

**gemma-4-12b-3060-vl** (`3060/gemma_diag.json`; 2 seats):

| answer | arms |
|---|---|
| `4c6078aabee9` (the reference) | ref and ref_again in three boots; `held_8`; `empty_seats_1` |
| `8c71573e5374` (`\bullet`, char 265) | beside_text in three boots and twice in one; beside_image (run b); beside_other_image; **`held_150`: the request alone, nothing decoding beside it, 150 text cells held on the other seat** |
| `6c61668e6287` ("Based on the image provided" for "the provided image", char 13; then the same content) | `held_1500` |

Every concurrent arm gave one answer, and the request ALONE gives that same answer byte for byte once the other seat
holds 150 cells: decoding beside another stream, text or image, adds nothing to the layout. The text-only control
(no image anywhere) moves the same way: alone twice `e252c8130369`; beside the text neighbour `d57cd0c766b9`
(char 64); 8 or 1,500 held cells `e71e453a6049` (char 13); 150 held cells `abc02b71cfa7` (char 64).

**paddle-ocr-vl-3060** (`3060/paddle_diag.json`, `3060/paddle_diag_tinyhead.json`, `3060/paddle_v3_tinyhead.json`;
6 seats; the head varied from the 2,047-cell default persona head to a 6-token one, `--set
prompt.persona_file=... --set knowledge.tokens_bin=...`, measurement only):

| answer | arms |
|---|---|
| `62281b6a4fa5` (the reference) | ref and ref_again in four boots and both heads; the server's unnamed, named and retried requests (both runs below); `empty_seats_2` (both heads); beside_other_image (2,047 head); beside_text twice and `held_150` (6-token head) |
| `5fde09e2a24c` (char 210) | beside_text_again, `held_150`, `held_1500` (2,047 head); beside_image, `held_8` (6-token head) |
| `25d83a972226` (char 210) | beside_text (2,047 head); `held_1500` (6-token head) |
| `2ae23c671eea` (char 239) | `held_8` (2,047 head) |
| `5255f7232291` (char 239) | beside_other_image (6-token head) |
| `cc4616e2dd37`, `c0e02dbde54a` (char 239, "Fig. 2. Polynomial model ...") | the gate's beside_text and beside_image (`paddle_v3.json`) |

- The answer is a fixed function of where the request's cells land: each alternative repeats wherever that layout
  recurs, and two of the three answers the request gives ALONE beside held text cells (`5fde09e2a24c`,
  `25d83a972226`) are exactly answers the concurrent arms gave.
- The sequence does not matter (`empty_seats`, and ref against ref_again on two seqs, are identical).
- The default head's length alone does not move the reference (2,047 cells and 6 give `62281b6a4fa5`), but which
  held-cell count reproduces which alternative changes with it.
- Every alternative is the same page read correctly up to a reading-order or punctuation near-tie ("S Kα₁,₂ (b)"
  against "S Kα₁,₂, (b)"; the table's angle row against the caption "Fig. 2. Polynomial model ..." or the body text
  "cattle samples analyzed ..."), parting at char 210-239 of 322; nothing of the other page appears beside it.
- The text-only control cannot run on paddle (an OCR model: every text completion is cut by the run-length guard
  after 48 tokens); `held_<N>`'s cells are text with no image anywhere, and the probe's neighbour scenario's
  `beside_text_install` (a text read of the image's cell count on another seat) parts at char 239, as the gate's
  arms.

The probe's neighbour scenario agrees (`neighbour.texts`): stream A's greedy text alone repeats, and beside an image
install it parts late on paddle (char 371 of 399), qwen3.5 (773 of 807) and gemma (314 of 953), and equally beside
a text completion and beside a text read with no image anywhere (qwen3.5 611 and 506, gemma 314 and 305, paddle 210
and 239); ovis and all four Mac configs are identical in every arm. So on these CUDA models any other seat's cells
move greedy output, image or not, as the earlier qwen3.5 and gemma records found.

What that means for V3: a request beside another lands on other cells than it does alone, and on paddle and gemma
that alone moves a near-tie token, so the strict byte-for-byte check fails there whatever the vision path does.
Whether the check should compare against the request alone at the same layout (held cells, no co-decoding: gemma's
`held_150` equals every concurrent arm byte for byte) is the operator's call; it was not changed here.

## Neighbour and session scenarios

| config | neighbour (alone repeats / install arm / full / text control / text-install control) | session (six checks) |
|---|---|---|
| paddle-ocr-vl-3060 (vision neighbour) | yes / parts 371 / identical (A ended first) / parts 210 / parts 239 | all pass |
| ovis-ocr2-3060 (vision neighbour) | yes / identical / identical / identical / identical | all pass |
| qwen3.5-9b-3060-vl | yes / parts 773 / parts 773 / parts 611 / parts 506 | all pass |
| gemma-4-12b-3060-vl | yes / parts 314 / parts 305 / parts 314 / parts 305 | all pass |
| qwen3.8-27b, -batched, -vision (vision neighbour); -nothink (text) | yes / identical / identical / identical / identical (each) | all pass with `--force-spares` (`mac/*_sess.json`) |

(`q38_sess.json`'s "2 again" row reads `end` 293 while its `kv_end` is 477 and its text equals turn 2's: the probe
reads `inst.n_tokens` as the stream retires; the same row reads 478 on -vision.)

## Routing and BUSY (paddle-ocr-vl-3060 as committed, through a real server)

`tools/routing_busy.py`: boots the config from the worktree (`api/main.py`, its own pid kept and signalled; the
worktree's pointer), then as a GraphQL client (`3060/paddle_routing2.json`):

- **A request naming the model is served batched**: `visionCompletion(model: "paddle-ocr-vl-3060")` -> handler
  "batched-engine", visionModel paddle-ocr-vl-3060, its text byte-identical to the unnamed request's and to the
  probe's reference (`62281b6a4fa5`). A request naming a model that is not loaded is refused `MODEL_NOT_LOADED`.
- **BUSY and its retry**: six sessions (`startSession`, TTL 900 s) hold all six seats (availableInstances 0,
  checkedOut 6); a named vision request then fails after 300.06 s, the config's `backend_timeout` (300), with
  `extensions.code` **BUSY** ("All inference instances are busy [vision] - try again later (seats=6)"). One session
  ended, the same request retried: served batched in 1.55 s, identical to the reference. All sessions ended: six
  seats free.
- **Seven image requests at once** (seats and streams six): all seven served batched, none BUSY; the seventh waits
  at the model's stream gate (9.0 s against 7.4-7.8 s), which has no timeout. Seven concurrent reads gave 0 (run 2)
  and 1 (run 1) answers equal to the alone answer: the layout effect above.
- Run 1 (`3060/paddle_routing.json`) held the seats with sessions of the default TTL, 300 s, equal to paddle's
  `backend_timeout`: all six expired at 300.0 s and the waiting request took a freed seat at 301.5 s, so it proved
  nothing about BUSY (and its "STILL RUNNING" stop is the script's own unreaped child, a zombie, after a clean
  shutdown: fixed in the script before run 2). Run 2 is the record.

## The context probe's vision rung (Mac, qwen3.8-27b, `--probe-no-write`)

`api/main.py --probe-context qwen3.8-27b --probe-no-write` from the worktree (`mac/ctxprobe/`): one rung at n_ctx
262,144 (the arithmetic's start, 64 KiB/token measured, the vision path's 1.4 GB counted, = the trained range):
**PASS**. The vision request (a 4,096 px image naming the model) was served on the batched engine at the
projector's maximum, 4,096 image tokens (install 21.1 s, 64 tokens); three text generations ok; KV 16,384 MiB, peak
wired 54.9 GB, no decode code. Ceiling 262,144, bound by the trained range. Nothing written; the config and the
worktree's pointer restored by the probe.

The probe finds its rung servers with `pgrep -f api/main.py` and SIGTERMs every match but itself
(`core/context_probe.py` `server_pids`/`stop_server`), which on the Mac would reach any other LLMVP (the website's) and
is the by-name lookup the machines' rules forbid. It ran with `tools/pgrep_descendants_only` first on PATH: it
lists only the probe's own descendants that run `api/main.py`, so only the rung server it started was signalled.
That stop path in the probe itself is unchanged and worth a look.

## Configs

No config needed a change on this evidence. Not changed, noticed: `paddle-ocr-vl`'s `backend_timeout` 300 equals a
session's default TTL (300), so a request waiting on seats held by idle default sessions is served as they expire
instead of failing BUSY.
