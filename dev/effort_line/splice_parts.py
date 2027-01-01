#!/usr/bin/env python3
"""Which part of a stale-body splice holds the old thinking level, and what a cheap recurrent state does under one (2026-12-29)

From branch kimi-tail-copy @ 43805f03, where it was written for Kimi K3.1 Pro; since 2026-12-31 it also runs a model on the plain hybrid memory and a config
that is not streamed (ON ANOTHER MODEL, below). What needs that branch's bundle (the m: states, Kimi itself) still needs it.

    splice_parts.py run  --config NAME --records DIR --case NAME=BODY,OLD,NEW [--case ...] --out DIR
                         [--states parts|cheap|all|KEY,...] [--free LIST] [--bundle B] [--ctx 8192] [--ubatch N] [--forced 64] [--cap 320]
                         [--answer 40] [--warm-turn TEXT] [--lean X]
    splice_parts.py run  ... --samples K [--lanes L] [--temperature 1.0] [--top-p 0.95] [--seed S] [--turn-text TEXT] [--probe QUESTION --expect REGEX]
                         [--probe-samples K] [--probe-cap N]
    splice_parts.py run|speed ... --split                                                      with a split config: its member evaluates its experts
                                                                                               a long history, sampled (LONG HISTORIES, below)
    splice_parts.py run  --model GGUF --bundle B --synthetic SEED --close-id ID --out DIR      a rehearsal on a tiny model
    splice_parts.py reach ... --states head,tail:512,...                                       how far each leaves the recurrent state from REPLAY's (REACH)
    splice_parts.py plan --records DIR --case NAME=BODY,OLD,NEW [--case ...] [--states ...]    the pieces and the cost; loads no model
    splice_parts.py show --out DIR                                                             the tables again, from what was written
    splice_parts.py speed --config NAME --records DIR --case ... [--lane-counts 1,2,3,5,1] [--seconds 60]     how fast lanes write side by side
    splice_parts.py pairs --out DIR [--seed S] [--context-tokens 6000]                         blinded pairs for a judge, from finished sampled runs
    splice_parts.py tally --out DIR                                                            the verdicts, the levels, the recall and THE RULE

    splice_parts.py run  --config qwen3.8-27b-cuda-tensor --records DIR --case NAME=BODY,100,10 ...   heads rendered at two efforts (ON ANOTHER MODEL)

THE QUESTION. A session's thinking level lives in its system head. LLMVP changes it under a session's body by the stale-body splice (inference/batched_engine.py,
HEAD SWAP ON THE RESTRICTED PROFILE): the new head whole, then the old seat's cells from the head's end on, by the tree's tail copy on Kimi K3.1's memory. On the
cards (2026-12-29, bundle kimi-tail-copy, 12 splices, no fault) the level did not take: the turn after a splice reasoned like the level the session CAME FROM, 4
of 4 (rice: max 127 tokens, low 55, low->max spliced 52, max->low spliced 94; jars: 189, 57, 65, 175), although the model, asked, named the NEW level, and the
same prompt read cold moved toward it. After a splice three things above the head are the old head's: the body's attention rows, the body's indexer keys, and
the recurrent state (which has integrated the old head's own tokens and never saw the new one). The operator: "Ideally, we can pin point the cause of the missed
swap. Whether or not we can fix it on this model, the understanding is worth the pursuit." This exchanges those three parts one at a time and reads what follows.

WHAT IT FOUND (the same day, on the cards, exact, four cases, 128 forced tokens): the recurrent state. A splice given REPLAY's state stood at 6 to 13 % of the
splice's distance from REPLAY, REPLAY given the old state at 59 to 96 %, the attention rows alone stale at 6 to 15 %, the indexer's keys at 2 to 3 %, which is
what one state built twice is apart there. The operator: "I would like to see a follow up that takes either a blank state or a state frozen after a little
generation and see how closly it reproduces the results reported above." Hence THE CHEAP STATES: REPLAY's state costs the whole body read again, they do not.

A CASE is four pieces of token ids: an old head, a new head of the same length, a body (the session's earlier turns as the seat holds them) and a turn (the next
user message and the generation prompt). --case takes them from LLMVP's token records (key prompt_ids, cut at the header's prompt.head and prompt.cached): the
body and the turn from BODY, the old head from OLD, the new head from NEW, each a path or a stamp in --records. --synthetic draws them for a model with no
template (two heads that differ in seven tokens near their start, as Kimi's do).

THE STATES (--states parts, the default), each a sequence that ends where the body ends; then the turn is read behind it.
                               head   body's attention rows   body's indexer keys   recurrent state   built by
  1 OLD                        old    old                     old                   old               [old head][body] read; untouched
  2 REPLAY (the reference)     new    fresh                   fresh                 fresh             [new head][body] read cold
  3 SPLICE                     new    stale                   stale                 stale             the new head whole, then OLD's tail by the tail copy: LLMVP's own
  4 SPLICE, fresh state        new    stale                   stale                 fresh             3, then REPLAY's recurrent state
  5 REPLAY, stale state        new    fresh                   fresh                 stale             a copy of 2, then OLD's recurrent state
  m:AKS, A K S in f / s        new    f fresh, s stale        f / s                 f / s             a third read of [new head][body] in cells of its own, each part
                                                                                                      then taken from REPLAY (f) or from OLD (s)
  The eight m: states are every mix of the three parts in the SAME cells: m:fff is 2 again and m:sss is 3 again, m:ssf is 4, m:ffs is 5; m:sff is "the body's
  attention rows alone stale" (6), m:fsf "the indexer keys alone stale" (7), m:fss and m:sfs the same two alone FRESH. The recurrent state goes between sequences as
  the PARTIAL sequence state (Context.state_seq_get / _set, flags 1): on this memory it holds the recurrent state alone, because neither cache has a sliding
  window and a cache without one writes nothing under that flag (the tree's llama_kv_cache::state_write; the run checks it: the PARTIAL bytes are found whole
  inside the full state, between the attention cells and the indexer's). One cache's rows go by Context.memory_measure_cp_rows (the tree's
  llama_memory_measure_cp_rows, a call made for this, shim capability memory_measure_rows). On a bundle without it the m: states are left out.

THE CHEAP STATES (--states cheap: these beside 2, 3 and 4; --states all: every state). Each but tail:N is the SPLICE, new head whole and every row and key of
the body the old seat's, with its recurrent state replaced by one that costs little:
  blank          no recurrent state: what a sequence has before its first token. Built from the PARTIAL state of a sequence that holds nothing: reading it
                 takes the sequence's recurrent cell away (llama_memory_recurrent::state_read_meta removes it and finds none to put back), and the next token
                 starts where a first token starts, from the zeroed state. The attention still reads the head and the body.
  head           the new head's own state, as its pinned sequence holds it at the head's end. Free in serving: the pin has it. The recurrent layers then
                 know the new head and nothing of the body.
  warm:N         the new head, a neutral turn (--warm-turn, rendered by the model's family; drawn at random for a model without one) and N tokens the model
                 writes greedily behind it and reads back; the state frozen there. The level in action, and another conversation: the turn must be no
                 case's own (WARM_TURN). warm:0 reads nothing: the head's state by this path. A model that ends its answer before N tokens is frozen
                 where it ended (the record says how many).
  tail-state:N   the head's state, then the body's LAST N tokens read behind it: the recurrent state tail:N ends with, and nothing else of it. Every row and
                 key of the body is still the old seat's.
  tail:N         not a splice past its first cells: the head's state is put where the tail begins, the old seat's cells from there on are dropped, and the
                 body's last N tokens are read again in place. Fresh: their attention rows, their indexer keys and the recurrent state, all three computed
                 behind the new head's rows, the OLD seat's rows of the body before them (stale, and attended to), and a recurrent state that never read
                 that earlier body. Stale: the rows and keys of the body before the tail. tail:all is the whole body read again behind the head, which is
                 REPLAY cold a second time, in other cells: what two reads of one prompt are apart, the null of every reading here.
  N of 16 and 64 (warm), 32 and 128 (tail, tail-state) by default; a tail as long as the body is tail:all, and its state alone would be 4 by another read.
  A recurrent state taken at one position goes under a sequence that ends at another, and the hybrid memory holds a sequence to ONE end (the smaller of its
  attention cells' and its recurrent cell's). So the state's position is rewritten first, and nothing else of it (Rig.at): the one field the tree writes it in
  (llama_memory_recurrent::state_write_meta: behind the cell count), with the memory asked where the state then is.
  KEEP IN VIEW: Kimi's attention takes no position input, so order reaches the model through the recurrent layers alone, and blank and head leave those layers
  with no body at all. What that costs is in the table and not hidden: a share of the splice's distance far above 100 %, and the answer written free.

THE IDENTITY CHECKS, run and printed before any reading, since a mixing bug would look like a finding. With the new head := the old head:
  to the bits   (every cell coincides) OLD built twice · SPLICE with its head forked from the pinned head OLD was forked from, against OLD · SPLICE built
                twice · REPLAY with its own recurrent state restored · warm:0 against head
  to the floor  4 and 5 and the m: states (a part of another read of the same prompt), against OLD · the whole tail against the same read made plainly on
                the same sequence · the blank state: a sequence that holds OLD's recurrent state and no cell else, then given the blank one, reads the turn
                as a sequence that holds NOTHING does (and without the blanking it does not: that distance is printed beside it)
  says          blank, head, tail:N, tail-state:N against OLD: what such a state costs where no level was to be changed. Printed, never a failure.
  the floor     the same prompt read twice into other cells: how far two exact reads of one thing are apart here. A "floor" line is held to ten times it.
A check that fails stops the run (exit 3) unless --despite-identity. They are read over the turn's own rows, so they cost no writing. On a machine that does
not read one state twice to the same bits nothing can be held to them: the run says so and holds those lines to the floor too. One line fails by design on a
model whose indexer pools its keys (qwen4exp, glm5-next) when the head ends inside a pool: the tail copy then gives the spliced sequence one cell of its own,
and SPLICE reads as OLD to rounding, not to the bits. Kimi's indexer keeps a key a token and shares every cell. Only the lines of the states asked for are run.

WHAT THE FLOOR IS WORTH. On the CPU it is rounding (1e-13). On the cards it read 0.03 to 0.07 nats (2026-12-29, Kimi K3.1 Pro, four cases), logits up to 10 apart,
and the second read is not why: OLD's OWN rows, keys and state, copied bit for bit into another read's cells, read the turn as far from OLD (m:sss against OLD,
0.03 to 0.15), while one state in the same cells read the same bits every time, 16 of 16. It is where the rows lie. The step that knows where a cell lies is the
CUDA attention kernel: it multiplies and sums in half precision within a tile of cells (ggml-cuda/fattn-tile.cuh: K·Q products in half2, VKQ_tile), a tile is a
run of cell indices, and rows in other cells fall into other tiles and round otherwise, at about one part in 2,000 where the CPU's float32 gives one in ten
million; 24 attention layers in 93 blocks carry it to the logits. (Read from the kernel, not measured apart from the rest; the CPU reads the same bits in other
cells at any top-k of the indexer.) And the turn's rows are where it weighs most: KL counts a difference of logits by how widely a row spreads its probability
(half the difference's variance under the row). A user's message is anyone's guess; the model's own continuation is mostly one token a row. Over REPLAY's
continuation the same difference of cells cost 0.001 to 0.002 (one state built two ways), where the splice stood at 0.05 to 0.07.
  So on such a machine a "floor" line catches only a state that is not the prompt at all: right states stood at up to 3.8 times the floor, and ten times it is
half a nat. What vouches for a mixed state there:
  the bits      the lines above that are held to them: the tail copy and the PARTIAL state, wherever cells coincide.
  TWINS         a state built two ways (by the tail copy or a copy and the PARTIAL state; by rows and state in the third read's cells) must read alike over
                REPLAY's continuation, the rows the readings are made on: within a tenth of the splice's own distance from REPLAY (2 to 4 % on the cards; a
                part left unexchanged stands at its whole share). Judged: a run whose twins disagree ends with exit 3 as one whose identity failed.
  the null      tail:all, where it is read: REPLAY's own prompt cold a second time. No state's distance from REPLAY means anything below it.

THE READINGS, a state, all against REPLAY:
  (a) teacher-forced. REPLAY writes its own answer greedily (--forced tokens at least, to its reasoning's end); every state then reads the turn and that
      continuation in one decode. At each of its positions: KL(REPLAY || state), whether the first choice is REPLAY's, and the probability the state gives the token
      that closes the reasoning (where REPLAY closed, the largest anywhere, and the first position at one half or more: a state that holds a lower level wants to
      close while REPLAY still reasons; --forced must reach that far). "of the splice": the state's mean KL as a share of SPLICE's. A part that holds the old
      level, alone stale (m:sff, m:fsf, 5), takes a large share; alone fresh (m:fss, m:sfs, 4), leaves a small one. A cheap state that does what REPLAY's state
      does stands where 4 stands; one that costs the model its place in the conversation stands above the splice.
  (b) free-running, for --free (every state read, unless given): greedy from the state to the reasoning's close and --answer tokens on, or --cap tokens of
      reasoning that never closed. Reasoning tokens are the tokens before the first close token (one token: the first of the family's thinking.close_tag, read
      from the vocabulary; --close-id for a model without one). The table ends with the answer's first 80 characters: a state that takes the level and loses
      the conversation shows there.
Exact routing unless --lean (the loader's LLAMA_MOE_STREAM_ROUTE_LEAN and _LOOKAHEAD_LEAN: then what is loaded steers the routing, a fourth thing a splice leaves).
A split config (model.moe_stream_split) is refused, as every gate refuses it, unless --split: then it runs in the exact shape of the same config without
its split, plus the split's options and the lean's switches as the server gives them (inference/load_options.py; on a split a lean favours the
member's experts with the store's), and the record says so ("split"). A measurement on two machines, never to be mixed with one made on one.
A streamed config runs in its own shape (onboarding/_gate.py config_run), with a sequence a head, four more, and logits for no more rows than a reading asks.

COST. Reads: each different head once; the body for OLD, REPLAY and each read the identity checks and the m: states need; a turn for every identity line and
free run; a turn and --forced tokens for every state; a tail again for each build of it. Writes: one answer for each --free state (its reasoning, the close
and --answer tokens; REPLAY's is the continuation), and the warm tokens. `plan` adds it up at --read-tps and --write-tps (short cases read at 7.4 tok/s on the
cards, a read of 50 to 250 tokens being far slower a token than a long prompt, and wrote 1.0: say so to it). On the host a run keeps one recurrent state (443 MiB on Kimi K3.1 Pro) for OLD, one for
REPLAY, and one for each cheap state made, until its case ends.

LONG HISTORIES (--samples K). The question after the cause was found: could tail:N serve production, where a session holds 5,000 to 50,000 tokens and
answers are long? The operator (2026-12-29): "Given the long form responses we should plan on having an opus agent judge the quality of the responses
next to each other blindly marking a better answer or level and running enough itterations that the statistics look meaningful."
  ONE BODY AT A TIME. A sampled run reads REPLAY's body, does all that stands on it, and reads OLD's in its place for the rest. Sequences share the cells one
  was copied from, so it holds two heads, one body, the longest tail and what is written behind them, on five sequences with one lane (two pinned heads,
  the body, the one a state is assembled on, the lane) and one more a lane. The exchanged parts (m:, replay+state) need two bodies at once: a run without
  --samples has them, on a short case. --ctx is what the cases need unless given, and one too small is refused before the model is loaded.
  THE IDENTITY CHECKS are the four that one body can give, all to the bits: the body built twice, the splice of its own tail under its own head, that splice
  twice, its own recurrent state restored. What needs a second read of the body was settled on the short cases.
  THE SAMPLES. K a state and question, each with a generator of its own (seed_of: --seed, the case, the question, the state, the sample's number), drawn from
  the distribution served (top-p, then the temperature), --cap tokens at most, REASONING INCLUDED, and kept whole: the tokens, the reasoning and the answer
  apart, whether it ended or was cut. A cap that cuts one level's long reasoning before its answer compares nothing: read "cut at the cap" first.
  replay2 is REPLAY's state written from again with other seeds: the control, which a fair judge finds even. The forced reading (a) is made for every
  other state, over REPLAY's greedy continuation (--forced tokens); there is no greedy free write.
  THE QUESTIONS. The record's own next turn, or --turn-text as the session's next user message; and --probe, a recall question about an early detail, asked of
  every state in place of the turn, its answers held to --expect (Python's re.search over the answer, not the reasoning). Its answer is a few words:
  --probe-samples and --probe-cap give it a count and a cap of its own (the turn's --samples and --cap unless given).
  LANES. --lanes L writes L samples in one decode, a token each. IT MAY NOT BE FASTER, so the default is 1: with experts in host memory (moe_stream_host_gib,
  as Kimi is served) the loader gives its host slots to passes of ONE token, and sweeps every larger one through the cards' prompt slots, reading from the
  drives what the host slots happen not to hold and leaving nothing there (the tree's build_moe_ffn, llama-moe-sweep.h). `speed` measures it. Under
  --lean what is loaded steers the routing, so lanes and one alone are then not the same measurement either: keep one count for all states of a run.

ON ANOTHER MODEL: THE CANARY, Qwen 3.8 27B (2026-12-31). The operator, of a level changed in a session of any hybrid: "it can wait until the Kimi strategies
are tested. I now recomend using the faster Qwen 3.8 27B as the canary instead of Kimi for the planned tests." What differs there:
  THE HEADS come from the config: --case NAME=BODY,OLD,NEW takes an effort (0 to 100) in place of a head's record, and the head is the one the server would
                 build, padded to one length whatever the config says (a splice and a tail keep the body's positions). The body and the turn are a record's.
  THE MEMORY     is the plain hybrid (qwen35): no indexer's keys, and a ranged copy that needs no asking.
  tail:N         starts from the new head's OWN recurrent state and never from the old one, so N has no old level to wear down: `head` (N of 0) already opened in the
                 new level's manner in 12 of 12 (HYBRID_CHECK.md section 9, its llama_splice). What N buys is the conversation those layers have forgotten, 48
                 of 64 layers on this model. Kimi's 32 and 128 are far too short to ask that of 25,000 to 84,000 tokens: 512, 2,048, 8,192 and 16,384.
  noise:N        REPLAY read a second time in decodes of N tokens: an exact state, and the scale for every distance. (tail:all on a machine that repeats itself
                 reads 0 and is no scale.)
  THE OPENING    of a state's answer: the distribution of the first token behind the turn against REPLAY's and against OLD's, and which is nearer ("either" where
                 those two do not differ); and of the samples, how many begin with words OLD's or REPLAY's samples begin with.
  REACH          `reach` builds each state and sets its recurrent state beside REPLAY's, a matrix a head in every recurrent block (the PARTIAL state's own layout), with a
                 distance a head as a share of REPLAY's. A read a tail, nothing generated. In the FIRST recurrent block the input is the same tokens' in both, so there it is
                 the gates and the erasure alone; above it the blocks below were wrong too. recurrent_reach.py prices the gates from the model file, and along a session.
  A SKETCH       of the history before the tail, for what a tail loses in the slow gates: sample:KxM+N reads K chunks of M tokens drawn evenly over the history with --seed,
                 in order and at their own positions, then the last N; overlap:KxM+N the K chunks that share most with the question (no pass of a model). Each chunk's rows
                 in the attention layers are fresh then, the rest of the body's stay the old head's. The state goes over what is left out as it is; sample-decayed:, overlap-decayed:
                 and tail-decayed:N scale it there by what each gate would have left (the prior's rates), which is done on the host: the state out and back for each gap.
  THE COST       of the change stands with each state: the tokens it read again and the seconds that took here.

THE JUDGE. `pairs` writes OUT/pairs/<id>.md, sample i of each state beside sample i of REPLAY, and of replay2 for the control: the session's earlier turns
(without the assistant's reasoning, cut from the front to --context-tokens), the user's message, two answers. No reasoning, no state's name; ids and which
answer comes first are drawn from --seed, half of a state's pairs each way. The key is OUT/key.json: KEEP IT FROM THE JUDGE, who should be able to read no
more than the pairs. REPLAY's answers come back in every state's pairs and could be known by it: OUT/batches.json deals the ids so that no batch
shows an answer twice, and one judge should see one batch. Verdicts go to OUT/verdicts/*.json, lists of {"pair": id, "verdict": "1" | "2" | "level",
"note": "..."}.

THE RULE, registered 2026-12-29 before any result, for the operator to check and to change (rule() is it in code). On long histories a state tail:N is
A CANDIDATE TO SERVE when
  (a) its answers are not judged worse than REPLAY's: the 95 % interval of its share of the decided pairs includes or lies above one half, with at least 40 pairs
      judged;
  (b) the level takes: its median reasoning tokens lie nearer REPLAY's than OLD's, in raises and in drops separately;
  (c) it recalls an early detail as often as REPLAY: the intervals of the two shares overlap.
The smallest N that meets all three is the candidate; if none does, none is served. The splice is the anchor that is expected to fail (b).
  What it cannot say: (a) and (c) are met by not showing a difference, so few pairs meet them easily. Of 40 decided pairs a state may lose 26 and still
  meet (a). Samples of one case are not independent either: many cases of few samples say more than the reverse.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import statistics
import struct
import sys
import time
import traceback
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

import numpy as np

LLMVP = Path(__file__).resolve().parents[2] / "llmvp"
sys.path.insert(0, str(LLMVP))
sys.path.insert(1, str(Path(__file__).resolve().parent))

import recurrent_reach as sketches  # noqa: E402

#: Context.state_seq_get / _set: the PARTIAL part of a sequence's state (ouro_llama.STATE_SEQ_PARTIAL).
PARTIAL = 1
#: A "floor" identity check passes within this many times the floor's own distance.
FLOOR_TIMES = 10.0
#: Below this mean KL two readings are the same for every purpose here (a floor of exactly 0 must not fail its neighbours).
KL_NOTHING = 1e-9
#: One state built two ways reads alike within this share of the splice's own distance from REPLAY (WHAT THE FLOOR IS WORTH).
TWIN_SHARE = 0.1
#: Where a PARTIAL sequence state holds its one recurrent cell's position: behind the context's header of eight bytes (a magic and the sequence it was
#: taken from) and the cell count (llama_memory_recurrent::state_write, state_write_meta). Rig.at does not trust it: it asks the memory.
POS_AT = 12
#: `plan` cannot tokenize: the neutral turn of the warm states taken as this many tokens (the default one is 35 in Kimi K3.1 Pro's vocabulary, with
#: its frame and the generation prompt).
WARM_TURN_GUESS = 35
#: The neutral turn the warm states are warmed by, unless --warm-turn. It must be NO case's own turn: the sessions of 2026-12-29 open with a
#: question about boiling an egg, and a state warmed by that question is the body's own opening answered again at the new level, not another
#: conversation (a state of its own kind: --warm-turn takes it).
WARM_TURN = "Which planet is known for its rings? Answer in one short sentence."

#: The most rows of a turn an identity line reads: the last ones (a turn of the caller's may be long, and a row is a vocabulary of logits on a card).
TURN_ROWS = 128
#: What the instrument wants of the context: at least this many cells.
LEAST_CELLS = 8192
#: `plan`: a read of fewer tokens than this goes at --short-tps (measured: a micro-batch of 512 reads at a third of the speed of one of 2,048).
SHORT_READ = 1024
#: Which cache's rows Context.memory_measure_cp_rows copies (ouro_llama.h OURO_ROWS_*, branch kimi-tail-copy): the attention cache's, the indexer's keys.
ROWS_ATTN, ROWS_IDX = 0, 1
#: The opening of a sample: its first tokens. And KL(REPLAY || OLD) of the first token below which the two open alike, so that no state is nearer to one.
OPENING_TOKENS, OPENS_ALIKE = 3, 0.01


class Shape(NamedTuple):
    """What `plan` prices a model with: bytes a cell, MiB a sequence, a (cells, sequences) known to fit, and tokens a second."""

    cell_bytes: int
    state_mib: float
    served: tuple
    read_tps: float
    short_tps: float
    write_tps: float


#: By family. Kimi K3.1 Pro: what a cell and a sequence take of the cards (configs/kimi-k3.1-pro/kimi-k3.1-pro.yaml, WHAT THE CARDS HOLD) and the shape it is
#: served in, which is known to fit. Qwen 3.8 27B on the rig's two cards: 64 KiB a cell and 149.6 MiB a sequence without a drafter's ring (the boots of 2026-12-20); read at about 1,200 tokens a
#: second (the stored arm), written by a probe like this one at about 55 (the checks of 2026-12-31); a short read's 600 is a guess.
SHAPES = {
    "kimi3": Shape(33_792, 443.1, (114_688, 2), 30, 7.4, 1.5),
    "qwen38": Shape(65_536, 149.6, (262_144, 3), 1_200, 600, 55),
}
#: A sampled run's heads: a case's two. A third takes the place of the one the case does not need.
SAMPLED_PINS = 2
#: `speed`: steps a count of lanes writes before its clock starts.
SETTLE = 5
#: Files of an OUT directory that are not a case's record.
KEY, BATCHES = "key.json", "batches.json"
#: What a pair shows where a sample ended before its answer began.
NO_ANSWER = "(no answer was written)"
#: The rule: pairs that must have been judged, and the two-sided 95 % point of the normal distribution.
RULE_PAIRS, Z95 = 40, 1.959964


# ── the pieces of a case ─────────────────────────────────────────────────────


class Case(NamedTuple):
    name: str
    old_head: list
    new_head: list
    body: list
    turn: list
    #: the two heads' efforts where the config renders them (rendered()); until then each head is a stand-in of its index, as long as a head can be
    efforts: tuple = ()


#: What a stand-in head is longer than the record's own: an effort's sentence and its fillers.
HEAD_ROOM = 64


def pieces(prompt_ids: Sequence[int], prompt: dict) -> tuple:
    """(head, body, turn) of a token record's prompt: ``prompt_ids`` cut where its header's ``prompt`` entry says the head ends and the kept part
    (what the seat held before this turn) ends."""
    ids = [int(t) for t in prompt_ids]
    head, cached, total = (int(prompt[k]) for k in ("head", "cached", "tokens"))
    if not (0 < head < cached < total == len(ids)):
        raise ValueError(
            f"a record with head {head}, cached {cached}, tokens {total} and {len(ids)} prompt ids has no head, body and turn"
        )
    return ids[:head], ids[head:cached], ids[cached:]


def find_record(directory: Optional[Path], name: str) -> Path:
    """A record by its path, or by its stamp in ``directory`` (<stamp>-<stream>.npz)."""
    path = Path(name).expanduser()
    if path.is_file():
        return path
    if directory is None:
        raise FileNotFoundError(f"{name}: no such file, and no --records to look in")
    found = sorted(Path(directory).expanduser().glob(f"{name}-*.npz"))
    if len(found) != 1:
        raise FileNotFoundError(
            f"{name}: {len(found)} records in {directory} begin with it"
        )
    return found[0]


def parse_case(text: str) -> tuple:
    """NAME=BODY,OLD,NEW -> (name, body, old, new); OLD and NEW two records, or two efforts (effort_of)."""
    name, sep, rest = text.partition("=")
    parts = [p.strip() for p in rest.split(",")]
    if not (sep and name.strip() and len(parts) == 3 and all(parts)):
        raise ValueError(f"--case {text!r}: NAME=BODY,OLD,NEW")
    if f"{name.strip()}.json" in (KEY, BATCHES):
        raise ValueError(f"--case {text!r}: {name.strip()}.json is a file of the pairs")
    return (name.strip(), *parts)


def effort_of(text: str) -> Optional[int]:
    """The effort a case names in place of a head's record: 0 to 100 in digits; None for a record (its stamp has six)."""
    return int(text) if text.isdigit() and len(text) <= 3 and int(text) <= 100 else None


def effort_case(name: str, body: tuple, old: int, new: int) -> Case:
    """A case whose heads the config will render at ``old`` and ``new``: stand-ins until then, which `plan` and the context are sized by."""
    if old == new:
        raise ValueError(f"{name}: {old} to {new}: nothing is exchanged")
    room = len(body[0]) + HEAD_ROOM
    return Case(name, [-1 - old] * room, [-1 - new] * room, list(body[1]), list(body[2]), (old, new))  # fmt: skip


def rendered(case: Case, head_at) -> Case:
    """``case`` with the heads ``head_at(effort)`` gives in the stand-ins' places."""
    if not case.efforts:
        return case
    old, new = ((list(head_at(e)), [], []) for e in case.efforts)
    made = case_of(case.name, ([], case.body, case.turn), old, new)
    return made._replace(efforts=case.efforts)


#: What fills a head up to another's length where the family's format names no filler of its own (system_block.head_filler): one control token the model never
#: writes. Qwen 3.8's did no visible harm (HYBRID_CHECK.md section 9) and is this instrument's alone: no config serves a padded head.
FILLERS = {"qwen38": "<|audio_pad|>"}


def filled(head: Sequence[int], plain: Sequence[int], longest: Sequence[int], filler: int) -> list:  # fmt: skip
    """``head`` with fillers up to ``longest``'s length, behind its effort's sentence or where one would stand: before the end it shares with ``plain``, the
    head at effort 0, which has no sentence (and for that head itself, before the end it shares with the longest).
    """
    other = longest if list(head) == list(plain) else plain
    same = 0
    while same < min(len(head), len(other)) and head[-1 - same] == other[-1 - same]:
        same += 1
    cut = len(head) - same
    return [*head[:cut], *[filler] * (len(longest) - len(head)), *head[cut:]]


def served_head(config):
    """effort -> the head ``config`` builds for it (preprocessing/builder.py, as the server does), filled up to the longest of its points' heads; each rendered
    once. From llmvp/: a config's persona is a path from there."""
    from formats.effort import effective_spec
    from formats.registry import get_renderer
    from inference.tokenizer import create_tokenizer, tokenize_text
    from preprocessing.builder import build_static_tokens

    schema = get_renderer(config.model.family).s
    text = schema.system_block.head_filler or FILLERS.get(schema.family)
    if config.model.reasoning_head_padding or not text:
        raise ValueError(f"{config.model.name}: no filler to make heads of one length with, or a config that pads its own")  # fmt: skip
    # a config that serves one level renders that one whatever is asked: here each effort's own is wanted
    model = config.model.model_copy(update={"thinking": "per_request"})
    config = config.model_copy(update={"model": model})
    points, built = [p.at for p in effective_spec(schema, model).points], {}
    (filler,) = tokenize_text(create_tokenizer(config), text, special=True)

    def plain(effort: int) -> list:
        if effort not in built:
            built[effort] = [int(t) for t in build_static_tokens(config, effort=effort)]
        return built[effort]

    def head_at(effort: int) -> list:
        longest = max((plain(e) for e in points), key=len)
        return filled(plain(effort), plain(0), longest, filler)

    return head_at


def case_of(name: str, body: tuple, old: tuple, new: tuple) -> Case:
    """A case from three records' pieces (each a (head, body, turn)): the body and the turn of ``body``, the head of ``old`` under them as the session had
    it, the head of ``new`` as the splice put it."""
    old_head, new_head = list(old[0]), list(new[0])
    if len(old_head) != len(new_head):
        raise ValueError(
            f"{name}: the old head has {len(old_head)} tokens and the new one {len(new_head)}: a splice needs heads of one length"
        )
    if old_head == new_head:
        raise ValueError(f"{name}: the old head is the new head: nothing is exchanged")
    return Case(name, old_head, new_head, list(body[1]), list(body[2]))


def read_pieces(path: Path) -> tuple:
    from inference.token_record import read_record

    record = read_record(path)
    return pieces(record.prompt_ids, record.header["prompt"])


def synthetic_case(
    seed: int,
    n_vocab: int,
    head: int,
    body: int,
    turn: int,
    avoid: Sequence[int] = (),
    differ_at: Optional[int] = None,
) -> Case:
    """Pieces for a model with no template: random ids, the two heads alike but for seven tokens. By default near their start, as Kimi's low and max
    heads differ (seven of 1,910, at 61 to 67: the effort message comes first); ``differ_at`` puts them elsewhere (a model of random weights forgets:
    its recurrent state holds a change only if it is near the head's end)."""
    rng = np.random.default_rng(seed)
    keep = np.setdiff1d(np.arange(1, n_vocab), np.asarray(list(avoid), dtype=np.int64))

    def draw(n):
        return [int(t) for t in rng.choice(keep, n)]

    at = max(1, head // 30) if differ_at is None else int(differ_at)
    if head < 12 or not 0 <= at <= head - 7:
        raise ValueError(
            f"a synthetic head of {head} tokens cannot differ in seven from {at} on"
        )
    old = draw(head)
    new = list(old)
    for i in range(at, at + 7):
        new[i] = int(rng.choice(keep[keep != old[i]]))
    return Case(f"synthetic-{seed}", old, new, draw(body), draw(turn))


# ── the states ───────────────────────────────────────────────────────────────


class State(NamedTuple):
    key: str
    title: str
    head: str
    cells: str  # the body's attention rows
    keys: str  # the body's indexer keys
    state: str  # the recurrent state
    built: str


_MATRIX_TITLES = {
    "fff": "2 again, in the third read's cells",
    "sss": "3 again, in the third read's cells",
    "ssf": "4 again",
    "ffs": "5 again",
    "sff": "6 attention rows alone stale",
    "fsf": "7 indexer keys alone stale",
    "fss": "6' attention rows alone fresh",
    "sfs": "7' indexer keys alone fresh",
}

DIRECT = (
    State("old", "1 OLD", "old", "old", "old", "old", "[old head][body] read"),
    State("replay", "2 REPLAY", "new", "fresh", "fresh", "fresh", "[new head][body] read cold"),  # fmt: skip
    State("splice", "3 SPLICE", "new", "stale", "stale", "stale", "the new head whole, OLD's tail by the tail copy"),  # fmt: skip
    State("splice+state", "4 SPLICE, fresh state", "new", "stale", "stale", "fresh", "3, then REPLAY's recurrent state"),  # fmt: skip
    State("replay+state", "5 REPLAY, stale state", "new", "fresh", "fresh", "stale", "a copy of 2, then OLD's recurrent state"),  # fmt: skip
)
MATRIX = tuple(
    State(
        f"m:{a}{k}{s}",
        _MATRIX_TITLES[a + k + s],
        "new",
        *({"f": "fresh", "s": "stale"}[x] for x in (a, k, s)),
        "a third read's cells, each part REPLAY's (f) or OLD's (s)",
    )
    for a, k, s in itertools.product("fs", repeat=3)
)
STATES = {s.key: s for s in (*DIRECT, *MATRIX)}
#: The control of a sampled run: REPLAY's state, written from a second time with seeds of its own. Read teacher-forced it would be REPLAY.
REPLAY2 = State("replay2", "2 REPLAY, a second sample set", "new", "fresh", "fresh", "fresh", "as 2; other seeds")  # fmt: skip
#: A state built two ways must read alike: (direct, in the third read's cells).
TWINS = (("replay", "m:fff"), ("splice", "m:sss"), ("splice+state", "m:ssf"), ("replay+state", "m:ffs"))  # fmt: skip
#: What the cheap states are read beside: the reference, the splice they are made of, and the splice with the state they stand in for.
ANCHORS = ("replay", "splice", "splice+state")
#: The cheap states read unless --states names others.
CHEAP = ("blank", "head", "warm:16", "warm:64", "tail:32", "tail:128", "tail:all", "tail-state:32", "tail-state:128")  # fmt: skip
GROUPS = {"parts": tuple(STATES), "cheap": (*ANCHORS, *CHEAP), "all": (*STATES, *CHEAP)}


def parse_cheap(key: str) -> Optional[tuple]:
    """(kind, N) of a cheap state's key: blank, head, warm:N, tail:N, tail-state:N; N a count of tokens, or None for a tail of the whole body
    (tail:all); and noise:N, which is not cheap, N its tokens a decode. None: not such a key.
    """
    kind, sep, n = key.partition(":")
    if kind in ("blank", "head"):
        return None if sep else (kind, None)
    if kind == "warm" and n.isdigit():
        return kind, int(n)
    if kind == "noise" and n.isdigit() and int(n) > 0:
        return kind, int(n)
    if kind in ("tail", "tail-state") and (n == "all" or (n.isdigit() and int(n) > 0)):
        return kind, None if n == "all" else int(n)
    return None


def state_of(key: str) -> State:
    """The state a key names: one of the thirteen, or a cheap one (THE CHEAP STATES)."""
    if key in STATES:
        return STATES[key]
    if key == REPLAY2.key:
        return REPLAY2
    parsed, s = parse_cheap(key), sketches.parse_sketch(key)
    if s is not None:
        how = {"tail": "", "sample": f"{s.k} chunks of {s.m} by chance, ", "overlap": f"{s.k} chunks of {s.m} by the question, "}[s.kind]  # fmt: skip
        lost = ", each gap's decay applied" if s.decayed else ""
        return State(key, f"{how}the last {s.n}{lost}", "new", "tail", "tail", "tail", "3, the head's state, those of the body's tokens read again at their own positions, the state carried over what is left out")  # fmt: skip
    if parsed is None:
        raise KeyError(f"no state {key!r}: {', '.join(STATES)}, replay2, blank, head, warm:N, tail:N, tail-state:N, tail:all, noise:N")  # fmt: skip
    kind, n = parsed
    if kind == "noise":
        return State(key, f"REPLAY again, {n} a decode", "new", "fresh", "fresh", "fresh", f"[new head][body] read again in decodes of {n} tokens")  # fmt: skip
    if kind == "blank":
        return State(key, "SPLICE, no state", "new", "stale", "stale", "blank", "3, then the state of a sequence that holds nothing")  # fmt: skip
    if kind == "head":
        return State(key, "SPLICE, the head's state", "new", "stale", "stale", "head", "3, then the pinned new head's recurrent state")  # fmt: skip
    if kind == "warm":
        return State(key, f"SPLICE, warmed {n} tokens", "new", "stale", "stale", "warm", "3, then the state behind the head, a neutral turn and N tokens written")  # fmt: skip
    if kind == "tail-state":
        last = "the whole body" if n is None else f"the last {n}"
        return State(key, f"SPLICE, state of {last}", "new", "stale", "stale", "tail", "3, then the recurrent state tail:N ends with")  # fmt: skip
    if n is None:
        return State(key, "REPLAY again, cold: the null", "new", "fresh", "fresh", "fresh", "the whole body read again behind the head, in place")  # fmt: skip
    return State(key, f"the last {n} read again", "new", "tail", "tail", "tail", "3, the head's state, the body's last N tokens read again in place")  # fmt: skip


def chosen(names: Sequence[str], body: int) -> list:
    """The states a case of ``body`` tokens is read in, in the order asked: each name a state's key or a group (parts, cheap, all). REPLAY is
    always among them. A tail as long as the body is the whole body: read in place it is tail:all, and as a state alone it would be 4 by another
    read, which is left out unless asked for by its own name (tail-state:all)."""
    keys: list = []
    for name in names:
        for key in GROUPS.get(name, (name,)):
            kind, n = parse_cheap(state_of(key).key) or (None, None)
            s = sketches.parse_sketch(key)
            if s is not None and s.reads > body:
                continue
            if kind in ("tail", "tail-state") and n is not None and n >= body:
                if kind == "tail-state":
                    continue
                key = "tail:all"
            if key not in keys:
                keys.append(key)
    return keys if "replay" in keys else ["replay", *keys]


def states_of_run(a, body: int) -> list:
    """The states a run reads a case of ``body`` tokens in. A sampled run holds one body at a time, REPLAY's and then OLD's: its states come in
    that order, and one that takes parts of both at once is refused."""
    keys = chosen(a.states, body)
    if not a.samples:
        if REPLAY2.key in keys:
            raise ValueError("replay2 is a second sample set: --samples")
        if any(k.startswith("noise:") for k in keys):
            raise ValueError("noise:N is a sampled run's scale: --samples")
        if any(map(sketches.parse_sketch, keys)):
            raise ValueError("a sketch (sample:, overlap:, ...-decayed:) is a sampled run's or reach's state")  # fmt: skip
        return keys
    both = [k for k in keys if k.startswith("m:") or k == "replay+state"]
    if both:
        raise ValueError(f"{', '.join(both)}: made of the cells of two bodies, and a sampled run holds one at a time")  # fmt: skip
    # OLD first of the others: what a state opens like is read against both
    first = [k for k in ("replay", REPLAY2.key, "old") if k in keys]
    return first + [k for k in keys if k not in first]


# ── readings ─────────────────────────────────────────────────────────────────


def logp(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def compare(ref: np.ndarray, got: np.ndarray, close: Optional[int] = None) -> dict:
    """``got`` against ``ref`` (logits, a row a position): KL(ref || got) in nats (mean and largest), the share of positions whose first choice is the
    same, the largest difference of two logits, whether every bit is the same, and the probability ``got`` gives the ``close`` token at each position.
    """
    ref, got = np.asarray(ref, np.float32), np.asarray(got, np.float32)
    if ref.shape != got.shape:
        raise ValueError(
            f"readings of {ref.shape} and {got.shape} are not of one continuation"
        )
    a, b = logp(ref), logp(got)
    kl = (np.exp(a) * (a - b)).sum(axis=1)
    out = {
        "kl": float(kl.mean()),
        "kl_max": float(kl.max()),
        "first": 100.0 * float((a.argmax(1) == b.argmax(1)).mean()),
        "max_abs": float(np.abs(ref - got).max()),
        "same_bits": bool(ref.tobytes() == got.tobytes()),
        "positions": int(len(kl)),
    }
    if close is not None:
        out["p_close"] = [float(p) for p in np.exp(b[:, close])]
    return out


def reasoning(tokens: Sequence[int], close: int) -> tuple:
    """(the tokens before the first ``close``, whether it was written)."""
    tokens = [int(t) for t in tokens]
    return (tokens.index(close), True) if close in tokens else (len(tokens), False)


def close_reading(p_close: Sequence[float], at: Optional[int]) -> dict:
    """What a state says of the reasoning's end along REPLAY's continuation: the probability of the close token where REPLAY wrote it (``at``; None if it
    did not within the continuation), and the first position at which the state gives it one half or more (None: nowhere).
    """
    first = next((i for i, p in enumerate(p_close) if p >= 0.5), None)
    return {
        "at_replays": None if at is None or at >= len(p_close) else float(p_close[at]),
        "first_half": first,
        "largest": float(max(p_close)) if len(p_close) else 0.0,
    }


def answer_of(tokens: Sequence[int], close: int, say, frame: Sequence[str] = ()) -> str:
    """What was written behind the reasoning's close ("" if it never closed), without the tags an answer is framed with: ``frame`` names the
    texts to drop from its start, in order (the close tag, the answer's opener)."""
    tokens = [int(t) for t in tokens]
    if close not in tokens:
        return ""
    text = say(tokens[tokens.index(close) :])
    for tag in frame:
        if tag and text.startswith(tag):
            text = text[len(tag) :]
    return text


def opens(row: np.ndarray, replay: np.ndarray, old: np.ndarray, say) -> dict:
    """How a state's answer opens: the distribution of its first token (``row``) against REPLAY's and OLD's, which of them it is nearer ("either" where those
    two open alike), and its first choice."""
    new_kl, old_kl, apart = (compare(x[None], y[None])["kl"] for x, y in ((replay, row), (old, row), (replay, old)))  # fmt: skip
    near = "either" if apart < OPENS_ALIKE else "new" if new_kl < old_kl else "old"
    return {"first": say(int(np.argmax(row))), "from_replay": new_kl, "from_old": old_kl, "apart": apart, "nearer": near}  # fmt: skip


def manner(states: dict, key: str) -> Optional[dict]:
    """Of ``key``'s samples of the turn, how many begin (OPENING_TOKENS) as a sample of REPLAY's does and none of OLD's ("new"), the other way round ("old"),
    as both or as neither; None without an OLD to tell them by, and for the two sets it is told by.
    """
    if not {"replay", "old"} <= states.keys() or key in ("replay", "old"):
        return None
    told_by = [k for k in ("replay", REPLAY2.key, "old") if k in states and k != key]
    begin = {k: [tuple(s["tokens"][:OPENING_TOKENS]) for s in states[k]["turn"]] for k in (*told_by, key)}  # fmt: skip
    old, n = set(begin["old"]), dict.fromkeys(("new", "old", "both", "neither"), 0)
    new = {t for k in told_by if k != "old" for t in begin[k]}
    for t in begin[key]:
        n["both" if t in new & old else "new" if t in new else "old" if t in old else "neither"] += 1  # fmt: skip
    return n


def twin_ok(twin: dict, splice_kl: Optional[float]) -> bool:
    """Whether one state built two ways reads alike: the same bits, or within TWIN_SHARE of the splice's own distance from REPLAY."""
    return bool(twin["same_bits"] or twin["kl"] <= max(TWIN_SHARE * (splice_kl or 0.0), KL_NOTHING))  # fmt: skip


class Sampling(NamedTuple):
    """How a sampled run writes: ``samples`` a state, each of ``cap`` tokens at most, ``lanes`` of them side by side."""

    samples: int
    temperature: float
    top_p: float
    seed: int
    cap: int
    lanes: int
    top_k: int = 0


def sampling_of(a, ask: str) -> Sampling:
    """How a run samples the question ``ask``: the recall question by its own count and cap, where they are given."""
    s = Sampling(a.samples, a.temperature, a.top_p, a.seed, a.cap, a.lanes, a.top_k)
    if ask != "probe":
        return s
    own = {"samples": a.probe_samples, "cap": a.probe_cap}
    return s._replace(**{k: v for k, v in own.items() if v is not None})


def seed_of(seed: int, *names) -> int:
    """The seed of one sample's generator, by the run's and the names of what it is: no two samples share one, whatever is run beside them."""
    text = "|".join(str(x) for x in (seed, *names))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:6], "big")


def choose(logits: np.ndarray, temperature: float, top_p: float, rng, top_k: int = 0) -> int:  # fmt: skip
    """A token drawn as the served chain draws it (ouro_llama/sampling.py with min-p and the penalties off): the ``top_k`` likeliest (0: all), of them those
    that reach ``top_p`` between them, cut on the model's own probabilities, then the temperature.
    """
    if temperature <= 0:
        raise ValueError(f"a sample needs a temperature above 0, not {temperature}")
    x = np.asarray(logits, np.float64)
    order = np.argsort(-x, kind="stable")[: top_k or None]
    p = np.exp(x[order] - x[order[0]])
    p /= p.sum()
    kept = min(int(np.searchsorted(np.cumsum(p), top_p)) + 1, len(p))
    q = p[:kept] ** (1.0 / temperature)
    at = np.searchsorted(np.cumsum(q), rng.random() * q.sum(), side="right")
    return int(order[min(int(at), kept - 1)])


def sample_record(tokens: Sequence[int], ended: bool, seed: int, close: int, say, frame: Sequence[str], closer: str) -> dict:  # fmt: skip
    """A sample as it is kept: every token chosen, and of their text the reasoning and the answer apart, the answer without its frame (``closer``:
    what the family writes between an answer and its end token)."""
    said = list(tokens[:-1] if ended else tokens)
    n, closed = reasoning(said, close)
    return {
        "tokens": list(tokens),
        "seed": seed,
        "ended": ended,
        "closed": closed,
        "reasoning_tokens": n,
        "reasoning": say(said[:n]),
        "answer": answer_of(said, close, say, frame).removesuffix(closer),
    }


# ── a session as text ────────────────────────────────────────────────────────


def messages(renderer, text: str) -> list:
    """[(role, text)] of a rendered part of a session, without its frames and without the assistant's reasoning; a message with nothing left (the
    opened answer a generation prompt ends with) is not among them."""
    t, mark = renderer.s.thinking, "\x00"
    if t.style != "inline_tags":
        raise ValueError(f"family {renderer.s.family}: a session is told apart by inline tags, and this family has none")  # fmt: skip
    openers, frames = {}, [renderer.answer_closer(), renderer.render_turn_transition(), renderer.s.tokens.gen_stop, t.content_open]  # fmt: skip
    for role in ("user", "assistant", "system"):
        opener, closer = join_text(renderer.render_message_segments(role, mark)).split(mark)  # fmt: skip
        frames.append(closer)
        if opener:
            openers[opener] = role
    cut = re.split("(" + "|".join(map(re.escape, openers)) + ")", text)
    out = []
    for opener, said in zip(cut[1::2], cut[2::2]):
        if t.open_tag:
            said = re.sub(re.escape(t.open_tag) + ".*?(" + re.escape(t.close_tag) + "|$)", "", said, flags=re.S)  # fmt: skip
        for frame in sorted(filter(None, frames), key=len, reverse=True):
            said = said.replace(frame, "")
        if said.strip():
            out.append((openers[opener], said.strip()))
    return out


def join_text(segments: Sequence[tuple]) -> str:
    return "".join(text for text, _framing in segments)


def level_of(renderer, head: str) -> Optional[int]:
    """The effort a head was rendered at, by the family's own effort message in it; None where it has none (then the turn's own depth decides)."""
    block = renderer.s.system_block
    message = block.pre_system or block.reasoning_prefix
    for point in renderer.s.effort.points if message else ():
        if point.line and message.format(reasoning=point.line) in head:
            return point.at
    return None


def direction(record: dict) -> Optional[str]:
    """Whether a case raises the level or drops it; None where a head does not say its level."""
    old, new = record["levels"]
    if old is None or new is None or old == new:
        return None
    return "raise" if new > old else "drop"


class Check(NamedTuple):
    """An identity check: what was read against what, how alike it must be ("bits" or "floor"; "says": it only says), and what it was."""

    name: str
    want: str
    same_bits: bool
    kl: float
    max_abs: float
    ok: bool


def judge(name: str, want: str, d: dict, floor: float, repeats: bool = True) -> Check:
    """``want`` "bits": every logit in the same bits. "floor": no further than FLOOR_TIMES the floor (two exact reads of one thing in other cells).
    "says": nothing is wanted, the line says what a state gives. ``repeats`` False: this machine does not read one state twice to the same bits, so
    nothing can be held to them, and "bits" is held to the floor.
    """
    if want not in ("bits", "floor", "says"):
        raise ValueError(
            f"{name}: a check is held to bits, floor or says, not to {want!r}"
        )
    near = d["kl"] <= max(FLOOR_TIMES * floor, KL_NOTHING)
    ok = want == "says" or d["same_bits"] or (near and (want == "floor" or not repeats))
    return Check(name, want, d["same_bits"], d["kl"], d["max_abs"], bool(ok))


def cost(
    cases: Sequence[Case],
    *,
    states: Sequence[str],
    free: Optional[Sequence[str]],
    forced: int,
    expect: int,
    answer: int,
    read_tps: float,
    write_tps: float,
) -> dict:
    """Tokens read and written by a run, and its minutes at the given speeds (the model's load is not in it). ``expect``: the reasoning tokens a
    free run writes, a guess; ``free``: the states written from (None: every one read; REPLAY always is). It follows identity() and measure()
    line by line: each different head once, then for a case what its identity checks and its readings read and write.
    """
    heads = {tuple(h) for c in cases for h in (c.old_head, c.new_head)}
    read = sum(len(h) for h in heads)
    written = 0
    for c in cases:
        keys = chosen(states, len(c.body))
        body, turn = len(c.body), len(c.turn)
        cheap = {k: parse_cheap(k) for k in keys if parse_cheap(k)}
        mixed = sum(k.startswith("m:") for k in keys)
        tails = {k: (kind, body if n is None else n) for k, (kind, n) in cheap.items() if kind in ("tail", "tail-state")}  # fmt: skip
        warm = max((n for kind, n in cheap.values() if kind == "warm"), default=None)
        # the identity checks: OLD, the second read, the third; six readings of the turn, and one or more for each state asked for
        lines = 6 + sum(k in keys for k in ("splice+state", "replay+state")) + mixed
        lines += (
            4 * ("blank" in cheap)
            + ("head" in cheap or warm is not None)
            + (warm is not None)
        )
        lines += len(tails) + ("tail:all" in tails)
        read += (2 + bool(mixed)) * body + lines * turn
        read += sum(
            n * (2 if k == "tail:all" else 1) for k, (_kind, n) in tails.items()
        )
        # the readings: REPLAY, the third read; the turn and the continuation a state; the turn a free run; a tail again a build
        wrote = [k for k in keys if free is None or k in free or k == "replay"]
        read += (
            (1 + bool(mixed)) * body + len(keys) * (turn + forced) + len(wrote) * turn
        )
        read += sum(
            n * (1 if kind == "tail-state" else 1 + (k in wrote))
            for k, (kind, n) in tails.items()
        )
        once = expect + 1 + answer
        written += max(forced, once) + (len(wrote) - 1) * once
        if warm:
            read += WARM_TURN_GUESS
            written += warm
    return {
        "read": read,
        "written": written,
        "heads": sum(len(h) for h in heads),
        "minutes": round(read / read_tps / 60 + written / write_tps / 60, 1),
    }


def cost_samples(cases: Sequence[Case], a, *, probe: int, read_tps: float, short_tps: float, write_tps: float, gain: float) -> dict:  # fmt: skip
    """What a sampled run reads and writes AT MOST (every sample to its cap), and its minutes, the model's load not in it. It follows
    identity_one_body() and measure_samples(). ``probe``: the recall question's tokens; ``gain``: how many times faster the lanes together write
    than one alone. ``items``: (what, tokens, kind), the kinds long and short reads, written (one token a decode) and sampled (on the lanes).
    """
    items, before = [], set()

    def read(what, n, times=1):
        if n and times:
            items.append((what, n * times, "long" if n >= SHORT_READ else "short"))

    for c in cases:
        keys, turn = states_of_run(a, len(c.body)), len(c.turn)
        asks = 1 + bool(probe)
        heads = {tuple(c.old_head), tuple(c.new_head)}
        for head in heads - before:
            read("the heads", len(head))
        before = heads
        read("REPLAY's body", len(c.body))
        read("the identity checks' turns", turn, 5)
        read("the continuation's turn", turn)
        items.append(("REPLAY's continuation", a.forced, "written"))
        if any(k not in ("replay", REPLAY2.key) for k in keys):
            read("OLD's body", len(c.body))
        warm = max((parse_cheap(k)[1] for k in keys if k.startswith("warm:")), default=0)  # fmt: skip
        if warm:
            read("the neutral turn", WARM_TURN_GUESS)
            items.append(("the warm tokens", warm, "written"))
        for k in keys:
            kind, n = parse_cheap(k) or (None, None)
            if kind == "noise":
                items.append((f"{k}, the whole body", len(c.body) * asks, "long" if n >= SHORT_READ else "short"))  # fmt: skip
            s = sketches.parse_sketch(k)
            if s is not None:
                read(f"{k} read again", s.reads, asks)
            if kind in ("tail", "tail-state"):
                n = len(c.body) if n is None else n
                read(f"{k} read again", n, asks if kind == "tail" else 1)
        read("the turn, a state", turn, len(keys))
        read("the recall question, a state", probe, len(keys))
        read("the continuation, a state", a.forced - 1, len(keys) - (REPLAY2.key in keys))  # fmt: skip
        turn_s, probe_s = (sampling_of(a, ask) for ask in ("turn", "probe"))
        wrote = [len(keys) * s.samples * s.cap for s in (turn_s, probe_s)][:asks]
        if probe and probe_s != turn_s:
            items += [("the turn's samples", wrote[0], "sampled"), ("the recall question's samples", wrote[1], "sampled")]  # fmt: skip
        else:
            items.append(("the samples", sum(wrote), "sampled"))
    n = {k: sum(t for _w, t, kind in items if kind == k) for k in ("long", "short", "written", "sampled")}  # fmt: skip
    seconds = n["long"] / read_tps + n["short"] / short_tps + n["written"] / write_tps + n["sampled"] / (write_tps * gain)  # fmt: skip
    return {**n, "items": items, "minutes": round(seconds / 60, 1)}


def cells_held(cases: Sequence[Case], a, probe: int) -> int:
    """The most cells a run holds at once: sequences share what one was copied from (kv_unified), so a fork costs only what is read behind it."""
    most = 0
    for c in cases:
        keys, body = states_of_run(a, len(c.body)), len(c.body)
        cheap = [parse_cheap(k) for k in keys if parse_cheap(k)]
        tail = max((body if n is None or kind == "noise" else n for kind, n in cheap if kind.startswith(("tail", "noise"))), default=0)  # fmt: skip
        tail = max([tail, *(s.reads for s in map(sketches.parse_sketch, keys) if s)])
        warm = max((WARM_TURN_GUESS + n for kind, n in cheap if kind == "warm"), default=0)  # fmt: skip
        heads = {tuple(c.old_head), tuple(c.new_head)}
        cap = max(sampling_of(a, ask).cap for ask in ("turn", "probe")[: 1 + bool(probe)])  # fmt: skip
        bodies, behind = 1, max(len(c.turn), probe) + a.forced + a.lanes * cap
        if not a.samples:
            heads = {tuple(h) for x in cases for h in (x.old_head, x.new_head)}
            bodies = 2 + any(k.startswith("m:") for k in keys)
            behind = len(c.turn) + max(a.forced, a.cap + a.answer)
        most = max(most, sum(map(len, heads)) + bodies * body + max(tail, warm) + behind)  # fmt: skip
    return most


def context_cells(cases: Sequence[Case], a, probe: int) -> int:
    """The context a run is given: --ctx, refused where the cases need more; or what they need, and LEAST_CELLS at least."""
    need = cells_held(cases, a, probe)
    if a.ctx is None:
        return max(LEAST_CELLS, -(-need // 1024) * 1024)
    if a.ctx < need:
        sys.exit(f"--ctx {a.ctx} is too small: this run needs {need:,} cells at once")
    return a.ctx


# ── the model ────────────────────────────────────────────────────────────────


def sequences(n_heads: int, lanes: int) -> int:
    """How many sequences a run needs (each 443 MiB of the cards on Kimi K3.1 Pro): with ``lanes``, a sampled run's two heads, one body, the
    sequence a state is assembled on and its lanes; without, a sequence a head and four more.
    """
    return SAMPLED_PINS + 2 + lanes if lanes else n_heads + 4


class Rig:
    """A context and its sequences: one a different head (pinned once), then OLD, REPLAY, the third read and the one a state is assembled on. With
    ``lanes``, a sampled run's: OLD and REPLAY are one sequence, which holds the one and then the other, there is no third read, and the lanes
    the samples are written on come last. ``indexed``: the memory with an indexer's cache beside the two, whose tail copy is asked for first.
    """

    def __init__(self, model, context, n_heads: int, ubatch: int, lanes: int = 0, indexed: bool = True):  # fmt: skip
        from ouro_llama.core import Batch

        self.m, self.c, self.ubatch, self.indexed = model, context, int(ubatch), indexed
        self.n_seq = sequences(n_heads, lanes)
        self.batch = Batch(self.ubatch, 0, self.n_seq)
        self.heads: dict = {}
        self._jumps: Optional[bool] = None
        self.pins = SAMPLED_PINS if lanes else n_heads
        if lanes:
            self.OLD = self.REPLAY = self.pins
            self.THIRD, self.WORK = None, self.pins + 1
        else:
            self.OLD, self.REPLAY, self.THIRD, self.WORK = range(self.pins, self.n_seq)
        self.LANES = range(self.WORK + 1, self.n_seq)
        self.read_tokens = self.written = self.sampled = 0
        self.read_s = self.write_s = self.sample_s = 0.0
        # the PARTIAL state of a sequence that holds nothing, taken while the work sequence does: no recurrent cell. Read onto a sequence
        # it takes that sequence's recurrent cell away, and the sequence's next token starts from the zeroed state a first token starts from
        self.blank = context.state_seq_get(self.WORK, PARTIAL)
        if not self.blank:
            raise RuntimeError("a sequence that holds nothing has no PARTIAL state here: no blank recurrent state to give")  # fmt: skip

    def read(self, seq: int, start: int, ids: Sequence[int], want: int = 0, block: int = 0, at: Optional[Sequence[int]] = None):  # fmt: skip
        """``ids`` onto ``seq`` from position ``start``, a decode a micro-batch (or ``block`` tokens, where fewer); the logits behind the last ``want`` of them. Every decode asks for a row
        at least: the tree's prompt pool aborts on one that asks none."""
        rows, t0 = [], time.monotonic()
        block = min(block or self.ubatch, self.ubatch)
        for lo in range(0, len(ids), block):
            part = ids[lo : lo + block]
            self.batch.reset()
            asked = []
            for j, tok in enumerate(part):
                wanted = lo + j >= len(ids) - want
                pos = start + lo + j if at is None else at[lo + j]
                self.batch.add_token(int(tok), pos, [seq], wanted or j == len(part) - 1)
                if wanted:
                    asked.append(j)
            if self.c.decode(self.batch) != 0:
                raise RuntimeError(
                    f"no room in the context for {len(ids)} tokens on sequence {seq}: a larger --ctx"
                )
            rows += [np.array(self.c.logits_ith(j), np.float32) for j in asked]
        took = time.monotonic() - t0
        if len(ids) == 1:
            self.written, self.write_s = self.written + 1, self.write_s + took
        else:
            self.read_tokens, self.read_s = self.read_tokens + len(ids), self.read_s + took  # fmt: skip
        return np.stack(rows) if rows else None

    def step(self, tokens: Sequence[tuple]) -> list:
        """One decode of a token each on several sequences ((sequence, position, token) each): the logits behind each, in that order."""
        t0 = time.monotonic()
        self.batch.reset()
        for seq, pos, token in tokens:
            self.batch.add_token(int(token), pos, [seq], True)
        if self.c.decode(self.batch) != 0:
            raise RuntimeError(f"no room in the context for a token on {len(tokens)} sequences: a larger --ctx")  # fmt: skip
        rows = [np.array(self.c.logits_ith(i), np.float32) for i in range(len(tokens))]
        self.sampled += len(tokens)
        self.sample_s += time.monotonic() - t0
        return rows

    def pin(self, tokens: Sequence[int], keep: Sequence[Sequence[int]] = ()) -> int:
        """The sequence that holds ``tokens`` as a pinned head; read the first time it is asked for. With every place taken, a head that is not
        among ``keep`` gives its own."""
        key = tuple(int(t) for t in tokens)
        if key not in self.heads:
            seq = next((s for s in range(self.pins) if s not in self.heads.values()), None)  # fmt: skip
            if seq is None:
                needed = {tuple(h) for h in keep}
                gone = next((h for h in self.heads if h not in needed), None)
                if gone is None or not keep:
                    raise RuntimeError("more different heads than the context was made for")  # fmt: skip
                seq = self.heads.pop(gone)
                self.clear(seq)
            self.read(seq, 0, key)
            self.heads[key] = seq
        return self.heads[key]

    def clear(self, seq: int) -> None:
        self.c.memory_seq_rm(seq, 0, -1)

    def copy(self, src: int, dst: int) -> None:
        self.c.memory_seq_cp(src, dst, -1, -1)

    def state(self, seq: int) -> bytes:
        """The recurrent state of ``seq`` (its PARTIAL state: 443 MiB a sequence on Kimi K3.1 Pro)."""
        got = self.c.state_seq_get(seq, PARTIAL)
        if not got:
            raise RuntimeError(
                f"sequence {seq} has no PARTIAL state: no recurrent state on this model"
            )
        return got

    def set_state(self, seq: int, state: bytes) -> None:
        if self.c.state_seq_set(state, seq, PARTIAL) != len(state):
            raise RuntimeError(
                f"the recurrent state was not read back whole onto sequence {seq}"
            )

    @property
    def jumps(self) -> bool:
        """Whether a read may go on at a position that does not follow the last one. The batch check of the tree says: with four positions a token (M-RoPE: Qwen)
        it asks only that they grow, with one (Kimi) that they follow (src/llama-batch.cpp, llama_batch_allocr::init). Asked once, on the empty work sequence,
        which it leaves empty."""
        if self._jumps is None:
            from ouro_llama.core import DecodeError

            self.clear(self.WORK)
            try:
                self.read(self.WORK, 0, [1, 1], at=[0, 5])
                self._jumps = True
            except (DecodeError, RuntimeError):
                self._jumps = False
            self.clear(self.WORK)
        return self._jumps

    def moved(self, state: bytes, was: int, pos: int) -> bytes:
        """``state`` with its position ``was`` rewritten to ``pos``, the one field (POS_AT)."""
        field = int.from_bytes(state[POS_AT : POS_AT + 4], "little", signed=True)
        if field != was:
            raise RuntimeError(
                f"a recurrent state taken at position {was} does not say position {was} where the tree writes it ({field}): not this layout"
            )
        return state[:POS_AT] + int(pos).to_bytes(4, "little", signed=True) + state[POS_AT + 4 :]  # fmt: skip

    def at(self, state: bytes, was: int, pos: int) -> bytes:
        """``state``, a recurrent state taken where a sequence ended at ``was``, as a sequence that ends at ``pos`` holds it. The hybrid memory
        holds a sequence to one end, the smaller of its attention cells' and its recurrent cell's, so the head's state cannot go under a body as
        it is. Its position is the one field rewritten (POS_AT), and that the field IS the position is asked of the memory: the state is read
        alone onto the empty work sequence, a recurrent cell and no other, and the sequence must then begin at ``pos``.
        """
        moved = self.moved(state, was, pos)
        if was == pos:
            return state
        self.clear(self.WORK)
        self.set_state(self.WORK, moved)
        got = self.c.memory_seq_pos_min(self.WORK)
        self.clear(self.WORK)
        if got != pos:
            raise RuntimeError(f"a recurrent state rewritten to position {pos}: the memory reads it at {got}")  # fmt: skip
        return moved

    def partial_is_the_recurrent_state_alone(self, seq: int) -> dict:
        """Where the PARTIAL state lies in the whole one. The indexed hybrid writes its attention cells, its recurrent state, its indexer cells, in that order,
        and under PARTIAL a cache without a window writes nothing: the PARTIAL bytes (behind an eight-byte header both have) must be found whole in the full
        state, with cells before and after them (the plain hybrid has no indexer: before them alone). Asked of a pinned head: the whole state of a long body is gigabytes.
        """
        part, full = self.c.state_seq_get(seq, PARTIAL), self.c.state_seq_get(seq, 0)
        at = full.find(part[8:], 8) if len(part) > 8 else -1
        before, after = at - 8, len(full) - at - (len(part) - 8)
        return {
            "partial_bytes": len(part),
            "full_bytes": len(full),
            "attention_bytes": before if at >= 0 else None,
            "indexer_bytes": after if at >= 0 else None,
            "alone": bool(at >= 0 and before > 0 and (after > 0) == self.indexed),
        }


class Bench:
    """One case on a rig: OLD and its pieces, and how each state is assembled on the rig's last sequence."""

    #: of the sketches: the seed of the chunks drawn, the question the chunks are chosen for (the case's turn unless set), and the prior's rate of each gate
    seed, asked, rates = 0, None, None

    def __init__(self, rig: Rig, case: Case, close: int, rows: bool, warm_turn: Sequence[int] = (), warm_ns: Sequence[int] = ()):  # fmt: skip
        self.rig, self.case, self.close, self.rows = rig, case, int(close), rows
        self.hlen = len(case.old_head)
        self.end = self.hlen + len(case.body) - 1
        heads = (case.old_head, case.new_head)
        self.head_old, self.head_new = (rig.pin(h, keep=heads) for h in heads)
        #: the warm states: the neutral turn, the counts asked for, and what the model wrote behind the turn ({"turn", "tokens"})
        self.warm_turn, self.warm_ns, self.warmed = (
            list(warm_turn),
            tuple(warm_ns),
            None,
        )
        #: recurrent states made for the cheap states, by (the pinned head's sequence, the state's key); a head's own under (head, None)
        self.cheap: dict = {}

    def based(self, seq: int, head: int) -> None:
        """[head][body] on ``seq``: the pinned head forked, the body read behind it into cells of the sequence's own."""
        r = self.rig
        r.clear(seq)
        r.copy(head, seq)
        r.read(seq, self.hlen, self.case.body)
        self.ends(seq)

    def read_old(self) -> None:
        """OLD, and its recurrent state kept on the host."""
        self.based(self.rig.OLD, self.head_old)
        self.state_old = self.rig.state(self.rig.OLD)

    def ends(self, seq: int, at: Optional[int] = None) -> None:
        at = self.end if at is None else at
        got = self.rig.c.memory_seq_pos_max(seq)
        if got != at:
            raise RuntimeError(
                f"sequence {seq} ends at {got}, "
                + (
                    f"the body at {at}"
                    if at >= 0
                    else "and one without a recurrent state ends nowhere (-1)"
                )
                + ": a state was not assembled"
            )

    def spliced(self, head: int) -> None:
        """LLMVP's splice on the (cleared) work sequence, in its order (BatchedEngine._splice_stale_body): the head whole, the tree asked, the tail."""
        r, c, w = self.rig, self.rig.c, self.rig.WORK
        r.copy(head, w)
        if r.indexed and not c.memory_seq_cp_tail_ok(r.OLD, w, self.hlen):
            raise RuntimeError(
                "the tree says its tail copy cannot run: this is not the indexed hybrid memory (kimi-k31, qwen4exp, glm5-next) on a bundle with "
                "capability seq_cp_tail_idx, or its pooled keys have no cell free"
            )
        c.memory_seq_cp(r.OLD, w, self.hlen, -1)

    def head_state(self, head: int) -> bytes:
        """The recurrent state the pinned ``head`` holds, at the head's end."""
        if (head, None) not in self.cheap:
            self.cheap[head, None] = self.rig.state(head)
        return self.cheap[head, None]

    def warm(self, head: int, ns: Sequence[int]) -> None:
        """The warm states for the counts ``ns``, each put at the body's end: the head forked on the work sequence, the neutral turn read behind
        it, and tokens written greedily and read back, the recurrent state taken where each count is reached. 0 reads nothing. A model that
        ends its answer sooner is frozen where it ended."""
        r, w = self.rig, self.rig.WORK
        r.clear(w)
        r.copy(head, w)
        taken, got = {}, []
        if 0 in ns:
            taken[0] = (r.state(w), self.hlen - 1)
        if max(ns) > 0:
            pos = self.hlen + len(self.warm_turn)
            token = int(r.read(w, self.hlen, self.warm_turn, 1)[-1].argmax())
            while len(got) < max(ns) and not r.m.token_is_eog(token):
                got.append(token)
                token = int(r.read(w, pos, [token], 1)[-1].argmax())
                pos += 1
                if len(got) in ns:
                    taken[len(got)] = (r.state(w), pos - 1)
            late = [n for n in ns if n not in taken]
            if late:
                ended = (r.state(w), pos - 1)
                taken.update({n: ended for n in late})
            self.warmed = {"turn": list(self.warm_turn), "tokens": got}
        r.clear(w)
        for n, (state, was) in taken.items():
            self.cheap[head, f"warm:{n}"] = r.at(state, was, self.end)

    def state_for(self, key: str, head: int) -> bytes:
        """The recurrent state of the cheap state ``key`` under ``head``, at the body's end; made once a head. It may use the work sequence."""
        if (head, key) not in self.cheap:
            kind, n = parse_cheap(key)
            if kind == "head":
                self.cheap[head, key] = self.rig.at(self.head_state(head), self.hlen - 1, self.end)  # fmt: skip
            elif kind == "warm":
                self.warm(head, [0] if n == 0 else sorted({n, *(m for m in self.warm_ns if m)}))  # fmt: skip
            else:  # tail-state: what the tail read again in place ends with
                self.build(f"tail:{'all' if n is None else n}", head, None, None)
                self.cheap[head, key] = self.rig.state(self.rig.WORK)
        return self.cheap[head, key]

    def spans_of(self, key: str) -> list:
        """The body's spans a sketch reads. One seed draws the same chunks for a sketch with the gaps' decay and without."""
        s, body = sketches.parse_sketch(key), self.case.body
        if s.kind == "overlap":
            pick = sketches.by_overlap(body, s.m, self.asked or self.case.turn)
        else:
            pick = sketches.by_chance(seed_of(self.seed, self.case.name, s.k, s.m, s.n))
        return sketches.spans(s, len(body), pick)

    def sketch(self, key: str, head: int) -> None:
        """The splice, the head's state where the first span begins, every span's cells let go, and its tokens read again at their own positions. The state goes over
        what is left out as it is: in one read where positions may jump, else taken out and put back at the next span's start. ``-decayed`` always does the
        second, and scales the state by what each gate would have left over the gap."""
        r, c, w, h = self.rig, self.rig.c, self.rig.WORK, self.hlen
        where, decayed = self.spans_of(key), sketches.parse_sketch(key).decayed
        in_one = r.jumps and not decayed

        def over(state, gap):
            if not decayed or not gap:
                return state
            if self.rates is None:
                raise RuntimeError(f"{key}: no rates to apply over a gap")
            return scaled(state, np.exp(-gap * self.rates), head_dim(r.m))

        made = r.at(over(self.head_state(head), where[0][0]), h - 1, h + where[0][0] - 1)  # fmt: skip
        r.clear(w)
        self.spliced(head)
        r.set_state(w, made)
        for lo, hi in where:
            if not c.memory_seq_rm(w, h + lo, h + hi):
                raise RuntimeError(f"the memory would not let cells {lo} to {hi} of the body go")  # fmt: skip
        body = self.case.body
        if in_one:
            places = [p for lo, hi in where for p in range(lo, hi)]
            r.read(w, None, [body[p] for p in places], at=[h + p for p in places])
            return
        before = where[0][0]
        for lo, hi in where:
            if lo != before:
                r.set_state(w, r.moved(over(r.state(w), lo - before), h + before - 1, h + lo - 1))  # fmt: skip
            r.read(w, h + lo, body[lo:hi])
            before = hi

    def build(self, key: str, head: int, fresh: Optional[int], state_fresh: Optional[bytes]) -> None:  # fmt: skip
        """State ``key`` on the rig's last sequence. ``head``: the pinned new head; ``fresh``: the cold read REPLAY (in the identity checks: the second
        read under the old head); ``state_fresh``: its recurrent state. The cheap states need neither.
        """
        r, c, w = self.rig, self.rig.c, self.rig.WORK
        if sketches.parse_sketch(key):
            self.sketch(key, head)
            self.ends(w)
            return
        kind, n = parse_cheap(key) or (None, None)
        last = len(self.case.body) if n is None else n
        made = None  # a cheap state's recurrent state: made first, on the work sequence
        if kind in ("head", "warm", "tail-state"):
            made = self.state_for(key, head)
        elif kind == "tail":
            made = r.at(self.head_state(head), self.hlen - 1, self.end - last)
        r.clear(w)
        if key == "old":
            r.copy(r.OLD, w)
        elif key in ("replay", "replay+state"):
            r.copy(fresh, w)
            if key == "replay+state":
                r.set_state(w, self.state_old)
        elif key in ("splice", "splice+state"):
            self.spliced(head)
            if key == "splice+state":
                r.set_state(w, state_fresh)
        elif key.startswith("m:"):
            a, k, s = key[2:]
            c.memory_measure_cp_rows(r.OLD if a == "s" else fresh, r.THIRD, self.hlen, ROWS_ATTN)  # fmt: skip
            c.memory_measure_cp_rows(r.OLD if k == "s" else fresh, r.THIRD, self.hlen, ROWS_IDX)  # fmt: skip
            r.set_state(r.THIRD, self.state_old if s == "s" else state_fresh)
            r.copy(r.THIRD, w)
        elif kind == "noise":
            r.copy(head, w)
            r.read(w, self.hlen, self.case.body, block=n)
        elif kind == "blank":
            self.spliced(head)
            r.set_state(w, r.blank)
        elif kind in ("head", "warm", "tail-state"):
            self.spliced(head)
            r.set_state(w, made)
        elif kind == "tail":
            # the state first: the recurrent memory lets no cell go that its state has read, and the head's state has read none of these
            self.spliced(head)
            r.set_state(w, made)
            if not c.memory_seq_rm(w, self.end - last + 1, -1):
                raise RuntimeError(f"the memory would not let the tail go: the last {last} cells of sequence {w}")  # fmt: skip
            r.read(w, self.end - last + 1, self.case.body[-last:])
        else:
            raise KeyError(f"no state {key!r}")
        self.ends(w, -1 if kind == "blank" else None)

    def turn_rows(self) -> np.ndarray:
        """The logits behind the tokens of the turn (its last TURN_ROWS), read behind the assembled state."""
        t = self.case.turn
        return self.rig.read(self.rig.WORK, self.end + 1, t, min(len(t), TURN_ROWS))

    def ask(self, turn: Sequence[int]) -> np.ndarray:
        """``turn`` read behind the assembled state: the logits that choose the first token of what is written."""
        return self.rig.read(self.rig.WORK, self.end + 1, turn, 1)[-1]

    def forced_behind(self, row: np.ndarray, continuation: Sequence[int]) -> np.ndarray:  # fmt: skip
        """forced(), where the turn has been read already and gave ``row``."""
        rest = list(continuation[:-1])
        if not rest:
            return row[None]
        at = self.end + 1 + len(self.case.turn)
        return np.concatenate([row[None], self.rig.read(self.rig.WORK, at, rest, len(rest))])  # fmt: skip

    def sample(self, row: np.ndarray, start: int, s: Sampling, seeds: Sequence[int]) -> list:  # fmt: skip
        """A sample a seed, each (its tokens, whether it ended or was cut at the cap): forked from the work sequence, which has read the turn and
        gave ``row``, and written from position ``start``. Lanes that write are decoded together, a token each; one that ends takes the next
        sample. The work sequence stays as it was."""
        r = self.rig
        waiting, free, lanes = list(enumerate(seeds)), list(r.LANES), {}
        got: list = [None] * len(seeds)
        while waiting or lanes:
            while waiting and free:
                seq, (i, seed) = free.pop(0), waiting.pop(0)
                r.clear(seq)
                r.copy(r.WORK, seq)
                rng = np.random.default_rng(seed)
                lanes[seq] = (
                    i,
                    rng,
                    [choose(row, s.temperature, s.top_p, rng, s.top_k)],
                )
            over = [q for q, (_i, _rng, t) in lanes.items() if len(t) >= s.cap or r.m.token_is_eog(t[-1])]  # fmt: skip
            for seq in over:
                i, _rng, tokens = lanes.pop(seq)
                got[i] = (tokens, bool(r.m.token_is_eog(tokens[-1])))
                r.clear(seq)
                free.append(seq)
            if over or not lanes:
                continue
            rows = r.step([(q, start + len(t) - 1, t[-1]) for q, (_i, _rng, t) in lanes.items()])  # fmt: skip
            for (_i, rng, tokens), after in zip(lanes.values(), rows):
                tokens.append(choose(after, s.temperature, s.top_p, rng, s.top_k))
        return got

    def forced(self, continuation: Sequence[int]) -> np.ndarray:
        """The logits that choose each token of ``continuation`` behind the state and the turn, in one decode."""
        ids = list(self.case.turn) + list(continuation[:-1])
        return self.rig.read(self.rig.WORK, self.end + 1, ids, len(continuation))

    def write(self, at_least: int, cap: int, answer: int = 0) -> list:
        """Greedy from the state: the turn read, then a token a decode, to the reasoning's close and ``answer`` tokens past it (and ``at_least``
        tokens in all), to the end of the turn, or to ``cap`` tokens of reasoning that never closed.
        """
        r, pos = self.rig, self.end + 1 + len(self.case.turn)
        got = [int(r.read(r.WORK, self.end + 1, self.case.turn, 1)[-1].argmax())]

        def done() -> bool:
            if r.m.token_is_eog(got[-1]):
                return True
            if self.close in got:
                return len(got) >= max(at_least, got.index(self.close) + 1 + answer)
            return len(got) >= cap

        while not done():
            got.append(int(r.read(r.WORK, pos, [got[-1]], 1)[-1].argmax()))
            pos += 1
        return got


def identity(bench: Bench, keys: Sequence[str]) -> tuple:
    """(the floor, the checks) with the new head := the old head, for the states ``keys``: every state of the thirteen must read as OLD does, and
    the cheap ones hold what the driver's head says of them."""
    r, w, case = bench.rig, bench.rig.WORK, bench.case
    head = bench.head_old
    bench.based(r.REPLAY, head)  # the second read: REPLAY under the old head
    state_same = r.state(r.REPLAY)
    mixed = [k for k in keys if k.startswith("m:")]
    if mixed:
        bench.based(r.THIRD, head)

    def rows(key):
        bench.build(key, head, r.REPLAY, state_same)
        return bench.turn_rows()

    old = rows("old")
    again = compare(old, rows("old"))
    replay = rows("replay")
    cold = compare(old, replay)
    floor = max(again["kl"], cold["kl"])
    splice = rows("splice")
    bench.build("replay", head, r.REPLAY, state_same)
    r.set_state(w, state_same)
    restored = bench.turn_rows()
    repeats = again["same_bits"]

    def held(name, want, d):
        return judge(name, want, d, floor, repeats)

    checks = [
        held("OLD built twice", "bits", again),
        held("3 SPLICE, its head forked from OLD's pinned head, against OLD", "bits", compare(old, splice)),  # fmt: skip
        held("3 SPLICE built twice", "bits", compare(splice, rows("splice"))),
        held("2 REPLAY with its own recurrent state restored, against REPLAY", "bits", compare(replay, restored)),  # fmt: skip
    ]
    if "splice+state" in keys:
        checks.append(held("4 SPLICE with the other read's recurrent state, against OLD", "floor", compare(old, rows("splice+state"))))  # fmt: skip
    if "replay+state" in keys:
        checks.append(held("5 the other read with OLD's recurrent state, against OLD", "floor", compare(old, rows("replay+state"))))  # fmt: skip
    checks += [held(f"{k} against OLD", "floor", compare(old, rows(k))) for k in mixed]

    cheap = {k: parse_cheap(k) for k in keys if parse_cheap(k)}
    if "blank" in cheap:

        def alone(*states):
            """The turn behind a sequence that holds no cell but a recurrent one: the states read onto it in turn."""
            r.clear(w)
            for state in states:
                r.set_state(w, state)
            return bench.turn_rows()

        nothing = alone()
        blanked = compare(nothing, alone(bench.state_old, r.blank))
        kept = compare(nothing, alone(bench.state_old))
        checks.append(held("blank: OLD's recurrent state alone on a sequence, then the blank one, against a sequence that holds nothing", "floor", blanked))  # fmt: skip
        checks.append(held("       the same without the blank one (what the line above could tell apart)", "says", kept))  # fmt: skip
        checks.append(held("blank against OLD", "says", compare(old, rows("blank"))))
    warm = any(kind == "warm" for kind, _ in cheap.values())
    if "head" in cheap or warm:
        of_head = rows("head")
        if "head" in cheap:
            checks.append(held("head against OLD", "says", compare(old, of_head)))
        if warm:
            checks.append(held("warm:0 against head", "bits", compare(of_head, rows("warm:0"))))  # fmt: skip
    for key, (kind, _n) in cheap.items():
        if key == "tail:all":
            r.clear(w)
            r.copy(head, w)
            r.read(w, bench.hlen, case.body)
            plain = bench.turn_rows()
            whole = rows(key)
            checks += [
                held("tail:all against the same read made plainly on the same sequence", "floor", compare(plain, whole)),  # fmt: skip
                held("tail:all against OLD (two reads of one prompt, again)", "says", compare(old, whole)),  # fmt: skip
            ]
        elif kind in ("tail", "tail-state"):
            checks.append(held(f"{key} against OLD", "says", compare(old, rows(key))))
    r.clear(r.REPLAY)
    r.clear(r.THIRD)
    r.clear(w)
    bench.cheap.clear()  # they were the old head's
    return {
        "kl": floor,
        "repeats": repeats,
        "twice": again,
        "other_cells": cold,
    }, checks


def say_partial(r: Rig, seq: int) -> dict:
    """Rig.partial_is_the_recurrent_state_alone, printed."""
    partial = r.partial_is_the_recurrent_state_alone(seq)
    print(
        f"  PARTIAL state of a head: {partial['partial_bytes']:,} bytes of {partial['full_bytes']:,}; "
        + (
            f"found whole behind {partial['attention_bytes']:,} bytes of attention cells and before {partial['indexer_bytes']:,} of indexer cells: "
            "the recurrent state alone"
            if partial["alone"]
            else "NOT found whole between two caches' cells: it is not the recurrent state alone here"
        ),
        flush=True,
    )
    return partial


def measure(bench: Bench, a, say, frame: Sequence[str] = ()) -> dict:
    """One case: the identity checks, then every state's readings against REPLAY."""
    r, case = bench.rig, bench.case
    t0 = time.monotonic()
    keys = [k for k in states_of_run(a, len(case.body)) if bench.rows or not k.startswith("m:")]  # fmt: skip
    bench.warm_ns = tuple(n for kind, n in filter(None, map(parse_cheap, keys)) if kind == "warm")  # fmt: skip
    partial = say_partial(r, bench.head_old)
    bench.read_old()
    floor, checks = identity(bench, keys)
    print_identity(floor, checks)
    record = {
        "case": case.name,
        "sizes": {"head": bench.hlen, "body": len(case.body), "turn": len(case.turn)},
        "close": bench.close,
        "partial": partial,
        "floor": floor,
        "identity": [c._asdict() for c in checks],
        "identity_ok": all(c.ok for c in checks) and partial["alone"],
    }
    if not record["identity_ok"] and not a.despite_identity:
        record["stopped"] = "an identity check failed"
        return record

    bench.based(r.REPLAY, bench.head_new)
    state_new = r.state(r.REPLAY)
    if any(k.startswith("m:") for k in keys):
        bench.based(r.THIRD, bench.head_new)

    def build(key):
        bench.build(key, bench.head_new, r.REPLAY, state_new)

    build("replay")
    answer = bench.write(a.forced, a.cap, a.answer)
    continuation = answer[: a.forced]
    at = continuation.index(bench.close) if bench.close in continuation else None
    build("replay")
    ref = bench.forced(continuation)
    record["continuation"] = {"tokens": continuation, "text": say(continuation), "close_at": at}  # fmt: skip
    print(
        f"  REPLAY's continuation: {len(continuation)} tokens, its reasoning closed at {at}\n{HEADER}",
        flush=True,
    )
    states = {}
    kept: dict = (
        {}
    )  # the direct states' readings, for the same state built the other way
    twins = dict(TWINS)
    for key in keys:
        if key == "replay":
            got, wrote = ref, answer
        else:
            build(key)
            got = bench.forced(continuation)
            wrote = None
            if a.free is None or key in a.free:
                build(key)
                wrote = bench.write(0, a.cap, a.answer)
        if key in twins:
            kept[key] = got
        d = compare(ref, got, bench.close)
        entry = {**state_of(key)._asdict(), "forced": d, "close": close_reading(d["p_close"], at)}  # fmt: skip
        if wrote is not None:
            n, closed = reasoning(wrote, bench.close)
            entry["free"] = {
                "reasoning_tokens": n,
                "closed": closed,
                "tokens": wrote,
                "text": say(wrote[:n]),
                "answer": answer_of(wrote, bench.close, say, frame),
            }
        for direct, rebuilt in TWINS:
            if key == rebuilt and direct in kept:
                entry["twin"] = {"of": direct, **compare(kept[direct], got)}
        states[key] = entry
        print_state(entry, states["splice"]["forced"]["kl"] if "splice" in states else None)  # fmt: skip
    splice_kl = states["splice"]["forced"]["kl"] if "splice" in states else None
    for entry in states.values():
        if "twin" in entry:
            entry["twin"]["ok"] = twin_ok(entry["twin"], splice_kl)
    record["states"] = states
    record["twins_ok"] = all(e["twin"]["ok"] for e in states.values() if "twin" in e)
    if "tail:all" in states:
        record["null"] = {"kl": states["tail:all"]["forced"]["kl"], "first": states["tail:all"]["forced"]["first"]}  # fmt: skip
    if bench.warmed:
        record["warm"] = {**bench.warmed, "turn_text": say(bench.warmed["turn"]), "text": say(bench.warmed["tokens"])}  # fmt: skip
    record["minutes"] = round((time.monotonic() - t0) / 60, 1)
    record["speeds"] = {
        "read_tps": round(r.read_tokens / r.read_s, 1) if r.read_s else None,
        "write_tps": round(r.written / r.write_s, 2) if r.write_s else None,
    }
    r.clear(r.REPLAY), r.clear(r.THIRD), r.clear(r.WORK), r.clear(r.OLD)
    bench.cheap.clear()
    return record


def identity_one_body(bench: Bench, head: int) -> tuple:
    """(the floor, the checks) a sampled run can make with one body in the cells, read under ``head``: every line is held to the bits, for every
    cell coincides. The lines that need a second read of the body (THE IDENTITY CHECKS, to the floor) belong to a short case.
    """
    r, w = bench.rig, bench.rig.WORK
    own = r.state(r.REPLAY)

    def rows(key):
        bench.build(key, head, r.REPLAY, own)
        return bench.turn_rows()

    read = rows("replay")
    again = compare(read, rows("replay"))
    splice = rows("splice")
    twice = compare(splice, rows("splice"))
    bench.build("replay", head, r.REPLAY, own)
    r.set_state(w, own)
    restored = bench.turn_rows()
    r.clear(w)
    lines = (
        ("the body as read, built twice", again),
        ("SPLICE of its own tail under its own pinned head, against it", compare(read, splice)),
        ("SPLICE built twice", twice),
        ("its own recurrent state restored, against it", compare(read, restored)),
    )  # fmt: skip
    checks = [judge(name, "bits", d, again["kl"], again["same_bits"]) for name, d in lines]  # fmt: skip
    return {"kl": again["kl"], "repeats": again["same_bits"], "twice": again, "other_cells": None}, checks  # fmt: skip


def measure_samples(bench: Bench, a, asks: dict, say, frame: Sequence[str], closer: str, facts: dict, save) -> dict:  # fmt: skip
    """One case, sampled, a body at a time: REPLAY's (the identity checks, its continuation, replay and replay2), then OLD's in its place (every other
    state). A state is built once a question of ``asks`` ({"turn": ids, "probe": ids}): the question read, the samples written on lanes forked
    behind it, and behind the turn REPLAY's continuation read. ``facts`` (told()) go into the record, which ``save`` is given after every state.
    """
    r, case = bench.rig, bench.case
    t0 = time.monotonic()
    how = {ask: sampling_of(a, ask) for ask in asks}
    keys = states_of_run(a, len(case.body))
    bench.warm_ns = tuple(n for kind, n in filter(None, map(parse_cheap, keys)) if kind == "warm")  # fmt: skip
    partial = say_partial(r, bench.head_new)
    began = time.monotonic()
    bench.based(r.REPLAY, bench.head_new)
    reread = {"read": len(case.body), "seconds": round(time.monotonic() - began, 2)}
    floor, checks = identity_one_body(bench, bench.head_new)
    print_identity(floor, checks)
    record = {
        **facts,
        "case": case.name,
        "kind": "samples",
        "finished": False,
        "sizes": {"head": bench.hlen, "body": len(case.body), "turn": len(case.turn)},
        "close": bench.close,
        "partial": partial,
        "floor": floor,
        "identity": [c._asdict() for c in checks],
        "identity_ok": all(c.ok for c in checks) and partial["alone"],
        "sampling": how["turn"]._asdict(),
        "states": {},
    }
    if "probe" in how:
        record["probe_sampling"] = how["probe"]._asdict()
    if not record["identity_ok"] and not a.despite_identity:
        record["stopped"] = "an identity check failed"
        r.clear(r.REPLAY)
        return record
    state_new = r.state(r.REPLAY) if "splice+state" in keys else None

    def build(key):
        bench.build("replay" if key == REPLAY2.key else key, bench.head_new, r.REPLAY, state_new)  # fmt: skip

    build("replay")
    continuation = bench.write(a.forced, a.forced)[: a.forced]
    at = continuation.index(bench.close) if bench.close in continuation else None
    record["continuation"] = {"tokens": continuation, "text": say(continuation), "close_at": at}  # fmt: skip
    print(f"  REPLAY's continuation: {len(continuation)} tokens, its reasoning closed at {at}\n{HEADER}", flush=True)  # fmt: skip
    ref, old_is_read, rows0 = None, False, {}
    for key in keys:
        if key not in ("replay", REPLAY2.key) and not old_is_read:
            r.clear(r.WORK)  # it shares the cells of REPLAY's body, which must go first
            bench.based(r.OLD, bench.head_old)
            old_is_read = True
        entry: dict = {**state_of(key)._asdict(), "cost": reread if key == "replay" else None}  # fmt: skip
        for ask, ids in asks.items():
            s = how[ask]
            read, began, bench.asked = r.read_tokens, time.monotonic(), ids
            build(key)
            entry["cost"] = entry["cost"] or {"read": r.read_tokens - read, "seconds": round(time.monotonic() - began, 2)}  # fmt: skip
            row = bench.ask(ids)
            seeds = [seed_of(s.seed, case.name, ask, key, i) for i in range(s.samples)]
            got = bench.sample(row, bench.end + 1 + len(ids), s, seeds)
            entry[ask] = [sample_record(t, ended, seed, bench.close, say, frame, closer) for (t, ended), seed in zip(got, seeds)]  # fmt: skip
            if ask == "turn" and key != REPLAY2.key:
                rows = bench.forced_behind(row, continuation)
                ref = rows if key == "replay" else ref
                entry["forced"] = compare(ref, rows, bench.close)
                entry["close"] = close_reading(entry["forced"]["p_close"], at)
                rows0[key] = row
                if "old" in rows0:
                    entry["opens"] = opens(row, rows0["replay"], rows0["old"], lambda t: say([t]))  # fmt: skip
        record["states"][key] = entry
        record["minutes"] = round((time.monotonic() - t0) / 60, 1)
        record["speeds"] = {
            "read_tps": round(r.read_tokens / r.read_s, 1) if r.read_s else None,
            "write_tps": round(r.written / r.write_s, 2) if r.write_s else None,
            "sample_tps": round(r.sampled / r.sample_s, 2) if r.sample_s else None,
        }
        print_sampled(entry, record)
        save(record)
    if bench.warmed:
        record["warm"] = {**bench.warmed, "turn_text": say(bench.warmed["turn"]), "text": say(bench.warmed["tokens"])}  # fmt: skip
    record["finished"] = True
    r.clear(r.OLD)
    r.clear(r.WORK)
    bench.cheap.clear()
    return record


# ── the recurrent state alone ────────────────────────────────────────────────


def state_rows(state: bytes, dim: int) -> list:
    """[(first byte, bytes)] of each recurrent block's matrices in a PARTIAL state of one sequence, as the tree writes it
    (llama_memory_recurrent::state_write, _meta, _data): behind the context's eight bytes the cell count, the cell's position and its count of sequences (0), "is it
    transposed" (0) and the layers; then type, size and row of each layer's convolution history, and the same of each layer's recurrence.
    """
    cells, _pos, seqs, transposed, _layers = struct.unpack_from("<IiIII", state, 8)
    at, rows = 28, []
    while at + 12 <= len(state):
        kind, size = struct.unpack_from("<iQ", state, at)
        rows.append((kind, at + 12, size))
        at += 12 + size
    half = len(rows) // 2
    whole = (cells, seqs, transposed, at) == (1, 0, 0, len(state)) and len(rows) == 2 * half  # fmt: skip
    if not (whole and half and all(k == 0 and n % (4 * dim * dim) == 0 for k, _, n in rows[half:])):  # fmt: skip
        raise RuntimeError("the recurrent state does not read as a matrix a head: not this layout")  # fmt: skip
    return [(lo, n) for _k, lo, n in rows[half:]]


def state_matrices(state: bytes, dim: int) -> np.ndarray:
    """[recurrent blocks][heads][dim][dim]: the recurrence's matrices, the key's dimensions last (state_rows)."""
    return np.stack([np.frombuffer(state, np.float32, n // 4, lo).reshape(-1, dim, dim) for lo, n in state_rows(state, dim)])  # fmt: skip


def scaled(state: bytes, by: np.ndarray, dim: int) -> bytes:
    """``state`` with each gate's part of it times ``by`` [blocks][gates]: a gate a head (its matrix), or one a key dimension of a head (Kimi)."""
    out = bytearray(state)
    for (lo, n), one in zip(state_rows(state, dim), by, strict=True):
        x = np.frombuffer(state, np.float32, n // 4, lo).reshape(-1, dim, dim)
        each = one.reshape(len(x), 1, -1)
        out[lo : lo + n] = (x * each.astype(np.float32)).tobytes()
    return bytes(out)


def state_distance(ref: np.ndarray, got: np.ndarray, gates: Optional[int] = None) -> np.ndarray:  # fmt: skip
    """[blocks][heads]: how far ``got`` is from ``ref``, as a share of ``ref``'s own size; or [blocks][gates], where a block has a gate a key dimension."""
    heads, d = ref.shape[1], got - ref
    how = "lhij->lh" if gates in (None, heads) else "lhij->lhj"
    size, off = (np.sqrt(np.einsum(how.replace("->", ",lhij->"), x, x)) for x in (ref, d))  # fmt: skip
    return (off / np.maximum(size, 1e-30)).reshape(len(ref), -1)


def head_dim(model) -> int:
    """The side of a head's matrix (Model.metadata): the delta rule's ssm.state_size, Kimi's kda.head_dim."""
    kv = model.metadata()
    arch = kv["general.architecture"]
    return int(kv.get(f"{arch}.ssm.state_size") or kv[f"{arch}.kda.head_dim"])


def measure_reach(bench: Bench, a, facts: dict, save) -> dict:
    """One case, every state built and its recurrent state set beside REPLAY's: a read a state and nothing written."""
    r, case, t0 = bench.rig, bench.case, time.monotonic()
    keys = [k for k in states_of_run(a, len(case.body)) if k not in ("replay", REPLAY2.key)]  # fmt: skip
    if "blank" in keys:
        raise ValueError("blank: a sequence without a recurrent state has none to compare")  # fmt: skip
    dim = head_dim(r.m)
    partial = say_partial(r, bench.head_new)
    bench.based(r.REPLAY, bench.head_new)
    floor, checks = identity_one_body(bench, bench.head_new)
    print_identity(floor, checks)
    record = {
        **facts,
        "case": case.name,
        "kind": "reach",
        "finished": False,
        "sizes": {"head": bench.hlen, "body": len(case.body), "turn": len(case.turn)},
        "close": bench.close,
        "partial": partial,
        "floor": floor,
        "identity": [c._asdict() for c in checks],
        "identity_ok": all(c.ok for c in checks) and partial["alone"],
        "states": {},
    }
    if not record["identity_ok"] and not a.despite_identity:
        record["stopped"] = "an identity check failed"
        return record
    state_new = r.state(r.REPLAY)
    ref, tau = state_matrices(state_new, dim), 1 / bench.rates
    record["time_constants"] = [[float(f"{x:.4g}") for x in row] for row in tau]
    r.clear(r.WORK)
    bench.based(r.OLD, bench.head_old)  # in REPLAY's place
    for key in keys:
        read, began = r.read_tokens, time.monotonic()
        bench.build(key, bench.head_new, None, state_new)
        cost = {"read": r.read_tokens - read, "seconds": round(time.monotonic() - began, 2)}  # fmt: skip
        d = state_distance(ref, state_matrices(r.state(r.WORK), dim), tau.shape[1])
        record["states"][key] = {**state_of(key)._asdict(), "cost": cost, "distance": [[round(float(x), 7) for x in row] for row in d]}  # fmt: skip
        record["minutes"] = round((time.monotonic() - t0) / 60, 1)
        record["speeds"] = {"read_tps": round(r.read_tokens / r.read_s, 1), "write_tps": None}  # fmt: skip
        print_reach(record["states"][key], tau, key == keys[0])
        save(record)
    record["finished"] = True
    r.clear(r.OLD)
    r.clear(r.WORK)
    return record


def print_reach(e: dict, tau: np.ndarray, first: bool) -> None:
    """A state's distance from REPLAY's, in the quick gates and in the slow ones (a time constant over sketches.SLOW tokens, by the prior)."""
    d, slow = np.array(e["distance"]), np.asarray(tau) > sketches.SLOW
    if first:
        print(f"  the recurrent state's distance from REPLAY's, as a share of its size, a gate; slow: {int(slow.sum()):,} of {slow.size:,} gates, over {sketches.SLOW:,} tokens")  # fmt: skip
        print(f"  {'state':28} {'read again':>10} {'s':>6} | {'quick: median':>13} {'90 %':>8} | {'SLOW: median':>12} {'90 %':>8} {'mean':>8} | {'first block':>11}")  # fmt: skip

    def said(x, *q):
        return " ".join(f"{100 * float(np.quantile(x, v)):>{w}.2f} %" for v, w in q) if x.size else "none"  # fmt: skip

    mean = f"{100 * float(d[slow].mean()):>6.2f} %" if slow.any() else ""
    print(f"  {e['key']:28} {e['cost']['read']:>10,} {e['cost']['seconds']:>6.1f} | {said(d[~slow], (0.5, 11), (0.9, 6))} | {said(d[slow], (0.5, 10), (0.9, 6))} {mean} | {said(d[0], (0.5, 9))}", flush=True)  # fmt: skip


# ── what is printed ──────────────────────────────────────────────────────────


def print_identity(floor: dict, checks: Sequence[Check]) -> None:
    print(
        "  IDENTITY (the new head := the old head; the turn's rows; KL in nats; [says]: nothing is wanted of the line)"
    )
    if not floor.get("repeats", True):
        print("    this machine does not read one state twice to the same bits: the [bits] lines are held to the floor")  # fmt: skip
    cold = floor["other_cells"]
    print(
        f"    the floor   one state read twice: {_near(floor['twice'])}   the same prompt read into other cells: "
        + (_near(cold) if cold else "not read (one body held at a time)")
    )
    for c in checks:
        what = "same bits" if c.same_bits else f"KL {c.kl:.2e}, largest logit difference {c.max_abs:.2e}"  # fmt: skip
        mark = "    " if c.want == "says" else "ok  " if c.ok else "FAIL"
        print(f"    {mark} [{c.want:5}] {c.name}: {what}", flush=True)


def _near(d: dict) -> str:
    return "same bits" if d["same_bits"] else f"KL {d['kl']:.2e} (largest logit difference {d['max_abs']:.2e})"  # fmt: skip


_COLUMNS = ("state", "head", "rows", "keys", "state", "KL mean", "KL max", "1st %", "of the splice", "at REPLAY's", "largest", ">=.5 at")  # fmt: skip
HEADER = (
    "  {:38} {:4} {:5} {:5} {:5} |    against REPLAY, teacher-forced    |  p(close) along it:           | written free:\n".format("", "", "", "", "")
    + "  {:38} {:4} {:5} {:5} {:5} | {:>9} {:>8} {:>6} {:>13} | {:>11} {:>8} {:>8} | reasoning tokens   the answer's first 80 characters".format(*_COLUMNS)
)  # fmt: skip


def print_state(e: dict, splice_kl: Optional[float]) -> None:
    f, c = e["forced"], e["close"]
    share = "" if not splice_kl or e["key"] in ("old", "replay") else f"{100 * f['kl'] / splice_kl:.0f} %"  # fmt: skip
    free = e.get("free")
    wrote = "" if free is None else f"{free['reasoning_tokens']}{'' if free['closed'] else '+ (not closed)'}"  # fmt: skip
    # a record written before the follow-up of 2026-12-29 has no answer: its free runs stopped at the close
    said = repr(free["answer"][:80]) if free and free["closed"] and "answer" in free else ""  # fmt: skip
    at = "" if c["at_replays"] is None else f"{c['at_replays']:.3f}"
    half = "" if c["first_half"] is None else str(c["first_half"])
    print(
        f"  {(e['key'] + '  ' + e['title'])[:38]:38} {e['head']:4} {e['cells']:5} {e['keys']:5} {e['state']:5} | {f['kl']:9.2e} {f['kl_max']:8.1e} "
        f"{f['first']:6.1f} {share:>13} | {at:>11} {c['largest']:8.3f} {half:>8} | {wrote:18} {said}",
        flush=True,
    )


def print_twins(states: dict) -> None:
    """A state built two ways (by the tail copy or a copy and the PARTIAL state; by rows and state in the third read's cells) must read alike."""
    for e in states.values():
        t = e.get("twin")
        if t:
            ok = "" if "ok" not in t else "ok   " if t["ok"] else "FAIL "
            print(f"  {ok}built two ways: {t['of']} against {e['key']}: {_near(t)}, first choices {t['first']:.1f} % the same")  # fmt: skip


def print_after(d: dict) -> None:
    """What stands under a case's table: the twins, the null, what the warm states were warmed by."""
    print_twins(d["states"])
    null, splice = d.get("null"), d["states"].get("splice", {}).get("forced", {}).get(
        "kl"
    )
    if null:
        share = f", {100 * null['kl'] / splice:.0f} % of the splice's" if splice else ""
        print(
            f"  the null (tail:all, REPLAY's own prompt read cold a second time): KL {null['kl']:.2e}{share}, first choices "
            f"{null['first']:.1f} % the same: no distance below it means anything"
        )
    if d.get("warm"):
        print(f"  warmed by {d['warm']['turn_text']!r}, {len(d['warm']['tokens'])} tokens written: {d['warm']['text'][:160]!r}")  # fmt: skip


def print_sampled(e: dict, record: dict) -> None:
    """A sampled state: its forced reading where it has one, then a line for each question's samples."""
    if "forced" in e:
        print_state(e, record["states"].get("splice", {}).get("forced", {}).get("kl"))
    else:
        print(f"  {e['key']}  {e['title']}")
    if e.get("cost"):
        line = f"      the change: {e['cost']['read']:,} tokens read again, {e['cost']['seconds']:g} s"  # fmt: skip
        o = e.get("opens")
        if o:
            line += f"; opens {o['first']!r}, {o['from_replay']:.3f} from REPLAY, {o['from_old']:.3f} from OLD: {o['nearer']}"  # fmt: skip
        print(line)
    for ask in ("turn", "probe"):
        if ask in e:
            n = [f"{s['reasoning_tokens']}{'' if s['closed'] else '+'}" for s in e[ask]]
            cut = sum(not s["ended"] for s in e[ask])
            line = f"      {ask}: {len(n)} samples, reasoning tokens {' '.join(n)}; {cut} cut at the cap"  # fmt: skip
            begins = ask == "turn" and manner(
                {**record["states"], e["key"]: e}, e["key"]
            )
            if begins:
                line += "; begin as " + ", ".join(f"{k} {n}" for k, n in begins.items())
            if ask == "probe" and record.get("probe"):
                line += f"; {recalled(record, e['key'])[0]} answers match {record['probe']['expect']!r}"  # fmt: skip
            print(line, flush=True)


def records(out: Path) -> list:
    """Every case's record in ``out``."""
    return [json.loads(p.read_text()) for p in sorted(out.glob("*.json")) if p.name not in (KEY, BATCHES)]  # fmt: skip


def show(out: Path) -> None:
    done = records(out)
    if not done:
        sys.exit(f"nothing written in {out}")
    for d in done:
        sizes = d["sizes"]
        print(f"\n{d['case']}: head {sizes['head']}, body {sizes['body']}, turn {sizes['turn']} tokens; close token {d['close']}")  # fmt: skip
        print_identity(d["floor"], [Check(**c) for c in d["identity"]])
        if "stopped" in d:
            print(f"  STOPPED: {d.get('stopped')}")
            continue
        if d.get("kind") == "reach":
            for i, e in enumerate(d["states"].values()):
                print_reach(e, np.array(d["time_constants"]), not i)
            continue
        cont = d["continuation"]
        if d.get("kind") == "samples":
            print(f"  {'finished' if d['finished'] else 'NOT FINISHED'}, {d['minutes']} min, speeds {d['speeds']}\n{HEADER}")  # fmt: skip
            for e in d["states"].values():
                print_sampled(e, d)
            continue
        print(
            f"  REPLAY's continuation: {len(cont['tokens'])} tokens, its reasoning closed at {cont['close_at']}; {d['minutes']} min, "
            f"reads {d['speeds']['read_tps']} and writes {d['speeds']['write_tps']} tok/s"
        )
        print(HEADER)
        splice = d["states"].get("splice", {}).get("forced", {}).get("kl")
        for e in d["states"].values():
            print_state(e, splice)
        print_after(d)
        for e in d["states"].values():
            if e.get("free"):
                print(f"   {e['key']}: {e['free']['text'][:220]!r}")


# ── running ──────────────────────────────────────────────────────────────────


def cases_from_records(a) -> list:
    made, read = [], {}
    for text in a.case:
        name, *names = parse_case(text)
        efforts = [effort_of(n) for n in names[1:]]
        if None not in efforts:
            if not a.config:
                raise ValueError(f"--case {text!r}: a head at an effort is a --config's")  # fmt: skip
            body = read_pieces(find_record(a.records, names[0]))
            made.append(effort_case(name, body, *efforts))
            continue
        paths = [find_record(a.records, n) for n in names]
        for p in paths:
            if p not in read:
                read[p] = read_pieces(p)
        made.append(case_of(name, *(read[p] for p in paths)))
    return made


class Loaded(NamedTuple):
    model: object
    context: object
    ubatch: int
    close: Optional[int]  # the token that closes the reasoning
    bundle: object
    renderer: object  # the family's, for a config; None for a model file
    frame: tuple  # the texts an answer is framed with behind the close token: the close tag, the answer's opener
    split: Optional[dict] = (
        None  # the split a --split run is made on: its members and its placement
    )
    indexed: bool = (
        True  # whether the memory has an indexer's cache beside the attention's and the recurrent state (indexed_memory)
    )
    config: object = None
    path: Optional[str] = None


def has(bundle, cap: str) -> bool:
    """Whether ``bundle`` has ``cap``; one this tree's bindings do not know of (branch kimi-tail-copy has two more) no bundle has here."""
    try:
        return bundle.has(cap)
    except KeyError:
        return False


def indexed_memory(path: str) -> bool:
    """Whether a model's memory is the indexed hybrid, whose splice is the tail copy; else it is the plain one (qwen35), and a ranged copy does."""
    from inference import gguf_sizes
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    arch = gguf_sizes.head(path)[0].get("general.architecture")
    return arch in LlamaCppBackend._WHOLE_SEQ_COPY_ARCHS


def plain_shape(config, a) -> tuple:
    """(model options, context options, environment) of a config that is not streamed: its own, without a drafter or its ring."""
    from inference.load_options import (
        bundle_environment,
        context_options,
        model_options,
    )

    m = config.model.model_copy(update={"n_ctx": a.ctx, "n_ubatch": a.ubatch or config.model.n_ubatch})  # fmt: skip
    co = context_options(m, n_threads=config.resources.cpu_threads)
    return model_options(m), co, bundle_environment(m, None)


def load(a, n_seq: int, rows_asked: int) -> Loaded:
    """A streamed config in its own shape (config_run), any other in its own options (plain_shape), with ``n_seq`` sequences (sequences()) and logits for ``rows_asked`` rows a decode; a
    model file as a small CPU load.
    """
    from inference.load_options import (
        bundle_environment,
        context_options,
        model_options,
    )

    close, renderer, frame, split, config = a.close_id, None, (), None, None
    needs = [("state_seq_ext", "the PARTIAL sequence state carries the recurrent state between sequences")]  # fmt: skip
    if a.config:
        from core.config import load_named_config, set_config
        from formats.registry import get_renderer
        from onboarding._gate import ShapeRefused, config_run

        config = load_named_config(a.config)
        set_config(config)
        m = config.model
        if not m.moe_stream and a.lean is not None:
            raise ShapeRefused(f"--lean: {m.name}: not a streamed model's config: nothing routes")  # fmt: skip
        shape = config
        if a.split:
            if m.split is None:
                raise ShapeRefused(f"--split: {m.name}: model.moe_stream_split is unset")  # fmt: skip
            off = {f: None for f in type(m).model_fields if f.startswith("moe_stream_split")}  # fmt: skip
            shape = config.model_copy(update={"model": m.model_copy(update=off)})
        if m.moe_stream:
            placed = config_run(shape, n_ctx=a.ctx, n_ubatch=a.ubatch)
            mo, co, env = placed.model, dict(placed.context), dict(placed.env)
        else:
            mo, co, env = plain_shape(config, a)
        if a.split:  # the server's own translation, the lean's switches with it
            leaned = m.model_copy(update={"moe_stream_lean": a.lean})
            mo = model_options(m)
            env.update(bundle_environment(leaned, placed.tiers))
            split = {"members": [str(x.address) for x in m.split.members], "placement": m.split.placement.name}  # fmt: skip
        elif a.lean is not None:  # NOT exact: what is loaded steers the routing
            env["LLAMA_MOE_STREAM_ROUTE_LEAN"] = env["LLAMA_MOE_STREAM_LOOKAHEAD_LEAN"] = f"{a.lean:g}"  # fmt: skip
        co["n_seq_max"] = n_seq
        # a decode that asks for more rows than this aborts; 0 would reserve a whole micro-batch of logits on the card with the output layer
        co["n_outputs_max"] = max(rows_asked, n_seq)
        os.environ.update(env)
        path, bundle = str(Path(m.path).expanduser()), a.bundle or m.ouro_bundle
        renderer = get_renderer(m.family).for_config(config)
        thinking = renderer.s.thinking
        close_tag, frame = thinking.close_tag, (thinking.close_tag, thinking.content_open or "")  # fmt: skip
    else:
        spec = {"n_ctx": a.ctx, "n_batch": a.ubatch or 64, "n_ubatch": a.ubatch or 64, "n_gpu_layers": 0, "kv_unified": True}  # fmt: skip
        mo, co = model_options(spec), context_options(
            spec, n_seq_max=n_seq, n_threads=4
        )
        path, bundle, close_tag = str(a.model), a.bundle, None
    import ouro_llama
    from ouro_llama.core import Context, Model

    indexed = indexed_memory(path)
    if indexed:
        needs.append(("seq_cp_tail_idx", "the splice is the tree's tail copy on the indexed hybrid memory"))  # fmt: skip
    loaded = ouro_llama.load(ouro_llama.resolve_bundle(bundle))
    if split:
        needs.append(("moe_split", "a member evaluates its experts"))
    for cap, why in needs:
        if not has(loaded, cap):
            sys.exit(f"bundle {bundle}: no capability {cap}: {why}")
    model = Model(path, mo)
    if close is None and close_tag:
        close = model.tokenize(close_tag, add_special=False, parse_special=True)[0]
    return Loaded(model, Context(model, co), co["n_ubatch"], close, loaded, renderer, frame, split, indexed, config, path)  # fmt: skip


def split_told(got: Loaded) -> dict:
    """{"split": what a run was split over and what its member did}, for a record; nothing for a run on one machine."""
    if got.split is None:
        return {}
    report = got.model.split_report()
    said = ("state", "requests", "timeouts", "failure", "member_build")
    return {"split": {**got.split, **{k: report.get(k) for k in said}}}


def generation(tokenize, renderer, turn: Sequence[int]) -> tuple:
    """(the effort, the tokens) of the generation prompt a case's own ``turn`` ends with: a turn made for the case asks as it asked."""
    turn = [int(t) for t in turn]
    for effort in (100, 0):
        prompt = tokenize(renderer.render_generation_prompt(effort))
        if prompt and turn[-len(prompt) :] == prompt:
            return effort, prompt
    raise ValueError("the case's turn ends with no generation prompt this family renders: no turn can be made like it")  # fmt: skip


def warm_ids(tokenize, renderer, text: str, turn: Sequence[int]) -> list:
    """The neutral turn of the warm states as the model's family renders one behind a head: the user's message, and the generation prompt the
    case's own ``turn`` ends with (its request thought or it did not; the warm turn asks as it asked).
    """
    _effort, prompt = generation(tokenize, renderer, turn)
    return tokenize(renderer.render_user(text)) + prompt


def turn_ids(tokenize, renderer, text: str, turn: Sequence[int]) -> list:
    """``text`` as the session's next user message (core/session_manager.py renders one so): the transition that closes the answer before it, where
    the case's own ``turn`` begins with one; the message, whose text is never read as control tokens; the generation prompt that ``turn`` ends
    with, which must open the reasoning. ``tokenize(text, special)``."""
    effort, prompt = generation(tokenize, renderer, turn)
    if not renderer.prefills_think_opener(effort):
        raise ValueError("the case's turn opens no reasoning: a sample's reasoning could not be told from its answer")  # fmt: skip
    closes = tokenize(renderer.render_turn_transition())
    out = closes if [int(t) for t in turn[: len(closes)]] == closes else []
    for part, framing in renderer.render_user_segments(text):
        out = out + tokenize(part, framing)
    return out + prompt


def synthetic_turn(seed: int, n_vocab: int, n: int, avoid: Sequence[int] = ()) -> list:
    """A neutral turn for a model with no template: other random ids than the case's."""
    rng = np.random.default_rng(seed + 7919)
    keep = np.setdiff1d(np.arange(1, n_vocab), np.asarray(list(avoid), dtype=np.int64))
    return [int(t) for t in rng.choice(keep, n)]


def sized_case(a) -> Case:
    """A synthetic case's sizes, before there is a vocabulary to draw it from."""
    return Case("synthetic", [0] * a.syn_head, [1] * a.syn_head, [0] * a.syn_body, [0] * a.syn_turn)  # fmt: skip


def tokens_guess(text: Optional[str]) -> int:
    """More tokens than ``text`` has as a turn, by its characters: what is reserved before the model, which counts them, is loaded."""
    return 0 if not text else 64 + len(text) // 2


def before_the_load(a) -> tuple:
    """(the cases, or None for a synthetic one; the run's sequences; the most rows a decode asks), with --ctx settled: what a run is refused for,
    it is refused for here, before a model of minutes is loaded."""
    cases = cases_from_records(a) if a.case else None
    sized = cases or [sized_case(a)]
    if a.turn_text:
        sized = [c._replace(turn=[0] * tokens_guess(a.turn_text)) for c in sized]
    a.ctx = context_cells(sized, a, tokens_guess(a.probe))
    for key in a.free or ():
        state_of(key)
    heads = len({tuple(h) for c in sized for h in (c.old_head, c.new_head)})
    rows = max(a.forced, min(TURN_ROWS, max(len(c.turn) for c in sized)))
    return cases, sequences(heads, a.lanes if a.samples else 0), heads, rows


def questions(a, got: Loaded, case: Case, ids) -> tuple:
    """(the case, its turn the one asked for; {"turn": ids, "probe": ids}) of a sampled run."""
    if got.renderer is None:  # a model with no template: the recall question is drawn
        asks = {"turn": case.turn}
        if a.probe:
            asks["probe"] = synthetic_turn(a.synthetic + 1, got.model.n_vocab, a.syn_turn, avoid=[got.close])  # fmt: skip
        return case, asks
    own = case.turn
    # the case's own turn too must open its reasoning: turn_ids says so where it does not
    made = turn_ids(ids, got.renderer, a.turn_text or "-", own)
    if a.turn_text:
        case = case._replace(turn=made)
    asks = {"turn": case.turn}
    if a.probe:
        asks["probe"] = turn_ids(ids, got.renderer, a.probe, own)
    return case, asks


def told(a, got: Loaded, case: Case, say, ids) -> dict:
    """What a judge and the tally are told of a case: the session's earlier turns and the turn's message as text, the heads' levels, the recall
    question."""
    r = got.renderer
    if r is None:
        session = [("session", say(case.body))]
        turn, levels = say(case.turn), [None, None]
    else:
        session = messages(r, say(case.body))
        turn = a.turn_text or "\n\n".join(text for _role, text in messages(r, say(case.turn)))  # fmt: skip
        levels = list(case.efforts) or [level_of(r, say(h)) for h in (case.old_head, case.new_head)]  # fmt: skip
        if not turn:
            raise ValueError(f"{case.name}: no user's message can be read out of its turn")  # fmt: skip
    return {
        "session": [{"role": role, "text": text, "tokens": len(ids(text, False))} for role, text in session],
        "turn": {"text": turn},
        "levels": levels,
        "probe": {"question": a.probe, "expect": a.expect} if a.probe else None,
    }  # fmt: skip


def run(a) -> None:
    cases, n_seq, n_heads, rows_asked = before_the_load(a)
    if a.samples and (a.out / "pairs").exists():
        sys.exit(f"{a.out}: pairs were already made of what is here: another --out")
    got = load(a, n_seq, rows_asked)
    model, close = got.model, got.close
    if close is None:
        sys.exit(
            "no close token: --close-id for a model whose family has no thinking.close_tag"
        )
    if cases is None:
        cases = [synthetic_case(a.synthetic, model.n_vocab, a.syn_head, a.syn_body, a.syn_turn, avoid=[close], differ_at=a.syn_differ_at)]  # fmt: skip
    if any(c.efforts for c in cases):
        head_at = served_head(got.config)
        cases = [rendered(c, head_at) for c in cases]
    rows = has(got.bundle, "memory_measure_rows")
    if not rows and not a.samples:
        print("this bundle has no memory_measure_rows: the m: states (one cache's rows exchanged) are left out", flush=True)  # fmt: skip
    a.out.mkdir(parents=True, exist_ok=True)

    def say(ids):
        return model.detokenize(list(ids), special=True).decode("utf-8", errors="replace")  # fmt: skip

    def ids(text, special=True):
        return model.tokenize(text, add_special=False, parse_special=special)

    frame = got.frame or (say([close]),)
    rig = Rig(model, got.context, n_heads, got.ubatch, a.lanes if a.samples else 0, got.indexed)  # fmt: skip
    rig._jumps = False if a.one_by_one else None
    drawn = [s for s in map(sketches.parse_sketch, a.states) if s]
    if drawn:
        _ = rig.jumps  # asked before any state is timed
    gated = a.what == "reach" or any(s.decayed for s in drawn)
    rates = sketches.prior(got.path).rates if gated else None
    failed = False
    for case in cases:
        asks = {}
        if a.samples:
            case, asks = questions(a, got, case, ids)
            context_cells([case], a, len(asks.get("probe", ())))  # by the real counts
        print(
            f"\n{case.name}: head {len(case.old_head)}, body {len(case.body)}, turn {len(case.turn)} tokens; close token {close}"
            + ("" if a.lean is None else f"; LEAN {a.lean:g}, not exact")
            + (f"; SPLIT {split_told(got)['split']}" if got.split else ""),
            flush=True,
        )
        if got.renderer is not None:
            warm = warm_ids(ids, got.renderer, a.warm_turn, case.turn)
        else:
            warm = synthetic_turn(a.synthetic, model.n_vocab, a.syn_turn, avoid=[close])
        about = {"config": a.config, "model": str(a.model) if a.model else None, "lean": a.lean}  # fmt: skip
        about |= {"forced": a.forced, "cap": a.cap, "answer": a.answer, "asked": list(a.states)}  # fmt: skip

        def save(record, name=case.name, about=about):
            path = a.out / f"{name}.json"
            part = path.with_suffix(".part")
            part.write_text(json.dumps({**record, **about, **split_told(got)}, indent=1, ensure_ascii=False))  # fmt: skip
            os.replace(part, path)

        bench = Bench(rig, case, close, rows, warm)
        bench.seed, bench.rates = a.seed, rates
        if a.what == "reach":
            record = measure_reach(bench, a, {}, save)
        elif a.samples:
            closer = got.renderer.answer_closer() if got.renderer else ""
            facts = told(a, got, case, say, ids)
            record = measure_samples(bench, a, asks, say, frame, closer, facts, save)  # fmt: skip
        else:
            record = measure(bench, a, say, frame)
        save(record)
        say_end(record)
        failed = failed or not record["identity_ok"] or not record.get("twins_ok", True)
    sys.stdout.flush()
    os._exit(3 if failed and not a.despite_identity else 0)  # the loader's threads


def say_end(record: dict) -> None:
    if "stopped" in record:
        print(f"  STOPPED: {record['stopped']} (--despite-identity reads on)", flush=True)  # fmt: skip
        return
    if record.get("kind") not in ("samples", "reach"):
        print_after(record)
    print(f"  {record['minutes']} min; speeds, tok/s: {record['speeds']}", flush=True)


def speed(a) -> None:
    """How fast the lanes write: REPLAY of the first case, its turn, then for each count of --lane-counts that many lanes, SETTLE steps and
    --seconds on the clock. A count said twice shows what drifts (what is loaded from one count to the next is not the same).
    """
    a.samples, a.lanes, a.states = 1, max(a.lane_counts), ("replay",)
    a.case = a.case[:1]
    cases, n_seq, n_heads, rows_asked = before_the_load(a)
    got = load(a, n_seq, rows_asked)
    model, close = got.model, got.close
    if close is None:
        sys.exit("no close token: --close-id")
    if cases and cases[0].efforts:
        cases = [rendered(cases[0], served_head(got.config))]
    case = cases[0] if cases else synthetic_case(a.synthetic, model.n_vocab, a.syn_head, a.syn_body, a.syn_turn, avoid=[close])  # fmt: skip
    rig = Rig(model, got.context, n_heads, got.ubatch, a.lanes, got.indexed)
    bench = Bench(rig, case, close, False)
    bench.based(rig.REPLAY, bench.head_new)
    bench.build("replay", bench.head_new, rig.REPLAY, None)
    row, start = bench.ask(case.turn), bench.end + 1 + len(case.turn)
    print(f"{case.name}: body {len(case.body)}, turn {len(case.turn)}; read at {rig.read_tokens / rig.read_s:.1f} tok/s", flush=True)  # fmt: skip
    counted = got.bundle.has("moe_stream_lean") and a.config

    def loads() -> dict:
        c = model.moe_stream_counters() if counted else {}
        return {k: c[k] for k in ("sweep_experts", "sweep_from_host", "sweep_reads") if k in c}  # fmt: skip

    one = None
    for at, n in enumerate(a.lane_counts):
        rngs = [np.random.default_rng(seed_of(a.seed, "speed", at, i)) for i in range(n)]  # fmt: skip
        lanes: dict = {}

        def advance():
            for seq, rng in zip(rig.LANES, rngs):
                tokens = lanes.get(seq, ())
                if not 0 < len(tokens) < a.cap or model.token_is_eog(tokens[-1]):
                    rig.clear(seq)
                    rig.copy(rig.WORK, seq)
                    lanes[seq] = [choose(row, a.temperature, a.top_p, rng, a.top_k)]
            rows = rig.step([(q, start + len(t) - 1, t[-1]) for q, t in lanes.items()])
            for (_q, tokens), rng, after in zip(lanes.items(), rngs, rows):
                tokens.append(choose(after, a.temperature, a.top_p, rng, a.top_k))

        for _ in range(SETTLE):
            advance()
        before, t0, steps = loads(), time.monotonic(), 0
        while time.monotonic() - t0 < a.seconds:
            advance()
            steps += 1
        took = time.monotonic() - t0
        tps, after = n * steps / took, loads()
        one = tps if n == 1 and one is None else one
        gain = f", {tps / one:.2f} times one lane" if one else ""
        each = "".join(f"; {k} {(after[k] - before[k]) / (n * steps):,.0f} a token" for k in after)  # fmt: skip
        print(f"  {n} lanes: {tps:.2f} tok/s together ({steps} steps, {took / steps:.2f} s each){gain}{each}", flush=True)  # fmt: skip
        for seq in lanes:
            rig.clear(seq)
    if got.split:
        print(f"  SPLIT {split_told(got)['split']}", flush=True)
    sys.stdout.flush()
    os._exit(0)  # the loader's threads


def shape_of(config: Optional[str]) -> tuple:
    """(the family, its Shape) `plan` prices by: a --config's, Kimi K3.1 Pro's without one."""
    from core.config import load_named_config

    family = load_named_config(config).model.family if config else "kimi3"
    if family not in SHAPES:
        sys.exit(f"{config}: plan has no prices for family {family}: SHAPES")
    return family, SHAPES[family]


def plan(a) -> None:
    a.family, a.shape = shape_of(a.config)
    for name in ("read_tps", "short_tps", "write_tps"):
        if getattr(a, name) is None:
            setattr(a, name, getattr(a.shape, name))
    cases = cases_from_records(a) if a.case else [sized_case(a)]
    if a.turn_text:
        cases = [c._replace(turn=[0] * tokens_guess(a.turn_text)) for c in cases]
    probe = tokens_guess(a.probe)
    for c in cases:
        if c.efforts:
            print(f"{c.name}: efforts {c.efforts[0]} to {c.efforts[1]}, heads of {len(c.old_head)} tokens at most, body {len(c.body)}, turn {len(c.turn)}\n"
                  f"  states: {', '.join(states_of_run(a, len(c.body)))}")  # fmt: skip
            continue
        differ = [i for i, (x, y) in enumerate(zip(c.old_head, c.new_head)) if x != y]
        print(
            f"{c.name}: head {len(c.old_head)} (the two differ in {len(differ)} tokens, at {differ[0]} to {differ[-1]}), body {len(c.body)}, "
            f"turn {len(c.turn)} tokens\n  states: {', '.join(states_of_run(a, len(c.body)))}"
        )
    heads = len({tuple(h) for c in cases for h in (c.old_head, c.new_head)})
    n_seq = sequences(heads, a.lanes if a.samples else 0)
    ctx = context_cells(cases, a, probe)

    shape, family = a.shape, a.family

    def mib(cells, seqs):
        return cells * shape.cell_bytes / 2**20 + seqs * shape.state_mib

    print(
        f"held at once: {n_seq} sequences and {cells_held(cases, a, probe):,} cells; a context of {ctx:,}. On {family} {mib(ctx, n_seq):,.0f} MiB of "
        f"the cards, where its served shape ({shape.served[0]:,} cells, {shape.served[1]} sequences) takes {mib(*shape.served):,.0f}; the compute buffers are not in it"
        + ("" if mib(ctx, n_seq) <= mib(*shape.served) else ": MORE THAN WHAT IS KNOWN TO FIT")  # fmt: skip
    )
    if not a.samples:
        n = cost(cases, states=a.states, free=a.free, forced=a.forced, expect=a.expect_tokens, answer=a.answer, read_tps=a.read_tps, write_tps=a.write_tps)  # fmt: skip
        print(
            f"cost: {n['read']:,} tokens read ({n['heads']:,} of them the heads) at {a.read_tps:g} tok/s and {n['written']:,} written at "
            f"{a.write_tps:g} (a free run taken as {a.expect_tokens} reasoning tokens, the close and {a.answer} of the answer): {n['minutes']} min, "
            "and the model's load"
        )
        return
    n = cost_samples(cases, a, probe=probe, read_tps=a.read_tps, short_tps=a.short_tps, write_tps=a.write_tps, gain=a.batch_gain)  # fmt: skip
    total: dict = {}
    for what, tokens, kind in n["items"]:
        total[what, kind] = total.get((what, kind), 0) + tokens
    speeds = {"long": a.read_tps, "short": a.short_tps, "written": a.write_tps, "sampled": a.write_tps * a.batch_gain}  # fmt: skip
    for (what, kind), tokens in total.items():
        print(f"  {what:32} {tokens:>8,} tokens  {tokens / speeds[kind] / 60:7.1f} min  ({kind}, {speeds[kind]:g} tok/s)")  # fmt: skip
    print(
        f"cost AT MOST, every sample written to its cap: {n['minutes']} min ({n['minutes'] / 60:.1f} h), and the model's load. The {a.lanes} lane(s) are taken "
        f"to write {a.batch_gain:g} times as fast as one (--batch-gain; `speed` measures it)"
    )


# ── the blinded pairs ────────────────────────────────────────────────────────


def sampled_records(out: Path) -> list:
    """The finished sampled runs in ``out``; one that is not finished is refused, for its last states are missing."""
    done = [d for d in records(out) if d.get("kind") == "samples"]
    if not done:
        sys.exit(f"{out}: no sampled run (run --samples) was written here")
    for d in done:
        if not d["finished"]:
            sys.exit(f"{out}: {d['case']} is not finished: run it again, or take its file away")  # fmt: skip
    return done


def context_text(session: Sequence[dict], budget: int) -> str:
    """The session's earlier turns, its last ``budget`` tokens of them (whole messages, and the end of the one the budget ends in), behind a line
    that says how much was left out."""
    total, room, shown = sum(m["tokens"] for m in session), budget, []
    for m in reversed(session):
        text = m["text"]
        if m["tokens"] > room:
            text = text[len(text) - len(text) * room // m["tokens"] :]
        took = min(m["tokens"], room)
        if took:
            shown.append(f"{m['role'].upper()}:\n{text}")
        room -= took
        if took < m["tokens"]:
            break
    cut = total - (budget - room)
    line = [f"[The first {cut:,} of the session's {total:,} tokens are left out here.]"]
    return "\n\n".join((line if cut else []) + shown[::-1])


def pair_text(pair: str, context: str, turn: str, one: str, two: str) -> str:
    return (
        f"# Pair {pair}\n\n## The session before this message\n\n{context}\n\n## The user's message\n\n{turn}\n\n"
        f"## Response 1\n\n{one or NO_ANSWER}\n\n## Response 2\n\n{two or NO_ANSWER}\n"
    )


def pairs(a) -> None:
    """THE JUDGE's pairs: OUT/pairs/<id>.md, the key in OUT/key.json, the ids in batches in OUT/batches.json."""
    done, folder = sampled_records(a.out), a.out / "pairs"
    if folder.exists():
        sys.exit(f"{folder}: pairs were made here already, and verdicts may name them")
    rng = np.random.default_rng(a.seed)
    states: list = []
    for d in done:
        states += [k for k in d["states"] if k != "replay" and k not in states]
    # half of a state's pairs show it first: which half is drawn
    all_of = {k: [(d, i) for d in done if k in d["states"] for i in range(len(d["states"][k]["turn"]))] for k in states}  # fmt: skip
    key, texts, batches = {}, {}, [[] for _ in states]
    for at, state in enumerate(states):
        first = [i % 2 == 0 for i in range(len(all_of[state]))]
        rng.shuffle(first)
        for j, ((d, i), mine_first) in enumerate(zip(all_of[state], first)):
            mine, replay = (d["states"][k]["turn"][i] for k in (state, "replay"))
            pair = rng.bytes(5).hex()
            if pair in key:
                raise RuntimeError(f"two pairs drew the id {pair}: another --seed")
            shown = [mine["answer"], replay["answer"]]
            context = context_text(d["session"], a.context_tokens)
            texts[pair] = pair_text(pair, context, d["turn"]["text"], *(shown if mine_first else shown[::-1]))  # fmt: skip
            key[pair] = {
                "case": d["case"],
                "sample": i,
                "state": state,
                "first": state if mine_first else "replay",
                "cut": not (mine["ended"] and replay["ended"]),
            }
            batches[batch_of(at, d["case"], i, len(states))].append(pair)
    folder.mkdir(parents=True)
    now = time.time_ns()
    for pair in sorted(texts):  # by id: neither the order nor the times follow the key
        path = folder / f"{pair}.md"
        path.write_text(texts[pair])
        os.utime(path, ns=(now, now))
    for batch in batches:
        batch.sort()
    (a.out / KEY).write_text(json.dumps({"seed": a.seed, "context_tokens": a.context_tokens, "pairs": key}, indent=1))  # fmt: skip
    (a.out / BATCHES).write_text(json.dumps(batches, indent=1))
    n = sum(p["cut"] for p in key.values())
    print(
        f"{len(key)} pairs of {len(done)} case(s) in {folder}, in {len(batches)} batches ({BATCHES}: one judge a batch); the key is {a.out / KEY}, which no "
        f"judge may see\n  {n} pairs show an answer that was cut at the cap or never begun"
    )


def batch_of(state: int, case: str, sample: int, n: int) -> int:
    """The batch of a pair: in none does an answer come twice, so REPLAY's are not known by their return."""
    return (state + seed_of(0, case, sample)) % n


# ── the tally ────────────────────────────────────────────────────────────────


def wilson(k: int, n: int) -> tuple:
    """The 95 % Wilson interval of a share ``k`` of ``n``; of nothing, everything."""
    if not n:
        return 0.0, 1.0
    p, z2 = k / n, Z95**2
    mid, half = p + z2 / (2 * n), Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, (mid - half) / (1 + z2 / n)), min(1.0, (mid + half) / (1 + z2 / n))


def sign_test(k: int, n: int) -> float:
    """The exact two-sided sign test: how often a fair coin's ``n`` throws split at least as unevenly as ``k`` and the rest."""
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2**n)


def median_difference(x: dict, y: dict, seed: int, draws: int = 10_000) -> tuple:
    """(median of ``x`` less median of ``y``, and its bootstrap 95 % interval): {case: values} each, drawn again within each case."""
    rng = np.random.default_rng(seed)

    def medians(by_case):
        drawn = [np.asarray(v)[rng.integers(0, len(v), (draws, len(v)))] for v in by_case.values()]  # fmt: skip
        return np.median(np.concatenate(drawn, axis=1), axis=1)

    d = medians(x) - medians(y)
    whole = [float(np.median(sum(map(list, v.values()), []))) for v in (x, y)]
    return whole[0] - whole[1], *(float(q) for q in np.percentile(d, (2.5, 97.5)))


def read_verdicts(out: Path, key: dict) -> dict:
    """{pair: verdict} of OUT/verdicts/*.json, each a list of {"pair", "verdict": "1" | "2" | "level", "note"}. Refused: a pair the key has not, a
    verdict that is none of the three, a pair judged twice and not alike, a pair not judged.
    """
    got: dict = {}
    for path in sorted((out / "verdicts").glob("*.json")):
        for row in json.loads(path.read_text()):
            pair, verdict = row["pair"], row["verdict"]
            if pair not in key:
                sys.exit(f"{path}: {pair}: there is no such pair in {out / KEY}")
            if verdict not in ("1", "2", "level"):
                sys.exit(f"{path}: {pair}: {verdict!r} is not one of 1, 2, level")
            if got.setdefault(pair, verdict) != verdict:
                sys.exit(f"{path}: {pair} was judged twice, {got[pair]} and {verdict}")
    missing = [p for p in key if p not in got]
    if missing:
        sys.exit(f"{len(missing)} of {len(key)} pairs have no verdict in {out / 'verdicts'}: {', '.join(missing[:5])} ...")  # fmt: skip
    return got


def count_judged(key: dict, verdicts: dict) -> dict:
    """{state: better, worse, level, and the share of the decided pairs it won against REPLAY}, whichever answer stood first."""
    out: dict = {}
    for pair, p in key.items():
        n = out.setdefault(p["state"], {"better": 0, "worse": 0, "level": 0})
        if verdicts[pair] == "level":
            n["level"] += 1
        else:
            n["better" if (verdicts[pair] == "1") == (p["first"] == p["state"]) else "worse"] += 1  # fmt: skip
    for n in out.values():
        decided = n["better"] + n["worse"]
        n["judged"] = decided + n["level"]
        n["share"] = n["better"] / decided if decided else None
        n["interval"] = wilson(n["better"], decided)
        n["p"] = sign_test(n["better"], decided)
    return out


def recalled(record: dict, state: str) -> tuple:
    """(how many of a state's answers to the recall question match --expect, of how many)."""
    answers = [s["answer"] for s in record["states"][state].get("probe", ())]
    if not answers:
        return 0, 0
    expect = re.compile(record["probe"]["expect"])
    return sum(bool(expect.search(t)) for t in answers), len(answers)


def unjudged(done: Sequence[dict], seed: int) -> dict:
    """What needs no judge. ``reasoning``: {"raise" | "drop" | None: {state: its reasoning tokens}}; ``probe``: {state: (right, of, interval)}."""
    reasoned: dict = {}
    probe: dict = {}
    for way in ("raise", "drop", None):
        of = [d for d in done if direction(d) == way]
        values: dict = {}
        cut: dict = {}
        for d in of:
            for key, e in d["states"].items():
                values.setdefault(key, {})[d["case"]] = [s["reasoning_tokens"] for s in e["turn"]]  # fmt: skip
                cut.setdefault(key, []).extend(not s["ended"] for s in e["turn"])
        table = {}
        for key, by_case in values.items():
            flat = sum(by_case.values(), [])
            row = {"n": len(flat), "median": statistics.median(flat), "mean": statistics.fmean(flat), "cut": sum(cut[key]) / len(flat)}  # fmt: skip
            for other in ("replay", "old"):
                # over the cases that have both states: a tail longer than a body is not among that case's
                both = by_case.keys() & values.get(other, {}).keys()
                if key != other and both:
                    x, y = ({c: v[c] for c in sorted(both)} for v in (by_case, values[other]))  # fmt: skip
                    row[other] = median_difference(x, y, seed)
            table[key] = row
        if table:
            reasoned[way] = table
    for d in done:
        for key in d["states"]:
            right, n = recalled(d, key)
            was = probe.get(key, (0, 0))
            probe[key] = (was[0] + right, was[1] + n)
    return {
        "reasoning": reasoned,
        "probe": {k: (right, n, wilson(right, n)) for k, (right, n) in probe.items() if n},  # fmt: skip
    }


def rule(judged: dict, alone: dict) -> dict:
    """THE RULE of the driver's head, for every tail:N and for the splice, its anchor: each of its three parts True, False, or None where it cannot be
    said yet, and the shortest tail that meets them all."""

    def not_worse(key):
        n = judged.get(key)
        if n is None or n["judged"] < RULE_PAIRS:
            return None
        return n["interval"][1] >= 0.5

    def takes(key):
        met = []
        for way in ("raise", "drop"):
            row = alone["reasoning"].get(way, {}).get(key)
            if row is None or "replay" not in row or "old" not in row:
                return None
            met.append(abs(row["replay"][0]) < abs(row["old"][0]))
        return all(met)

    def recalls(key):
        mine, replay = (alone["probe"].get(k) for k in (key, "replay"))
        if mine is None or replay is None:
            return None
        return mine[2][0] <= replay[2][1] and replay[2][0] <= mine[2][1]

    tails = sorted((parse_cheap(k)[1], k) for k in judged if k.startswith("tail:") and k != "tail:all")  # fmt: skip
    names = [k for _n, k in tails]
    said = {k: {"a": not_worse(k), "b": takes(k), "c": recalls(k)} for k in (*names, "splice") if k in judged}  # fmt: skip
    return {
        "states": said,
        "candidate": next((k for k in names if all(v is True for v in said[k].values())), None),
    }  # fmt: skip


def _share(k: int, n: int, interval: tuple) -> str:
    return f"{k}/{n}" + (f" = {100 * k / n:.0f} % ({100 * interval[0]:.0f} to {100 * interval[1]:.0f})" if n else "")  # fmt: skip


def print_judged(title: str, judged: dict) -> None:
    print(f"\n{title}\n  {'state':16} {'better':>6} {'worse':>6} {'level':>6}   of the decided, won (95 %)      sign test")  # fmt: skip
    for key, n in judged.items():
        name = key + (" (the control)" if key == REPLAY2.key else "")
        decided = n["better"] + n["worse"]
        print(f"  {name:22} {n['better']:>4} {n['worse']:>6} {n['level']:>6}   {_share(n['better'], decided, n['interval']):28}   p = {n['p']:.3f}")  # fmt: skip


def print_unjudged(alone: dict) -> None:
    for way, table in alone["reasoning"].items():
        name = {"raise": "RAISES", "drop": "DROPS", None: "cases whose heads say no level"}[way]  # fmt: skip
        print(f"\nREASONING TOKENS, {name} (differences of medians, bootstrap 95 %; a sample cut in its reasoning counts what it wrote)")  # fmt: skip
        print(f"  {'state':16} {'n':>4} {'median':>8} {'mean':>8}   {'from replay':26} {'from old':26} cut at the cap")  # fmt: skip
        for key, row in table.items():
            far = [f"{row[o][0]:+.0f} ({row[o][1]:+.0f} to {row[o][2]:+.0f})" if o in row else "" for o in ("replay", "old")]  # fmt: skip
            print(f"  {key:16} {row['n']:>4} {row['median']:>8.0f} {row['mean']:>8.0f}   {far[0]:26} {far[1]:26} {100 * row['cut']:.0f} %")  # fmt: skip
    if alone["probe"]:
        print("\nTHE RECALL QUESTION: answers that match --expect")
        for key, (right, n, interval) in alone["probe"].items():
            print(f"  {key:16} {_share(right, n, interval)}")


def tally(a) -> dict:
    """The verdicts against the key, what needs no judge, and the rule; printed, and returned."""
    done, path = sampled_records(a.out), a.out / KEY
    if not path.is_file():
        sys.exit(f"{path}: no key: `pairs` first")
    key = json.loads(path.read_text())["pairs"]
    verdicts = read_verdicts(a.out, key)
    judged = count_judged(key, verdicts)
    print_judged("AGAINST REPLAY, judged blind", judged)
    whole = {p: v for p, v in key.items() if not v["cut"]}
    if len(whole) < len(key):
        print_judged(f"THE SAME, the {len(whole)} pairs of {len(key)} in which both answers are whole", count_judged(whole, verdicts))  # fmt: skip
    decided = [v for v in verdicts.values() if v != "level"]
    first = {"k": decided.count("1"), "n": len(decided)}
    first["interval"] = wilson(first["k"], first["n"])
    print(f"\nTHE JUDGE: the response shown first won {_share(first['k'], first['n'], first['interval'])} of the decided pairs")  # fmt: skip
    alone = unjudged(done, a.seed)
    print_unjudged(alone)
    met = rule(judged, alone)
    print(f"\nTHE RULE (a: not judged worse, {RULE_PAIRS} pairs at least; b: the level takes, in raises and in drops; c: recalls as often)")  # fmt: skip
    say = {True: "yes", False: "NO", None: "cannot be said"}
    for name, parts in met["states"].items():
        print(f"  {name:16} " + "   ".join(f"{k}: {say[v]:14}" for k, v in parts.items()))  # fmt: skip
    print(f"  the candidate to serve: {met['candidate'] or 'none'}")
    return {"judged": judged, "first_position": first, **alone, "rule": met}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument(
        "what", choices=("run", "reach", "plan", "show", "speed", "pairs", "tally")
    )
    ap.add_argument("--config", help="a model's config, run in its own shape")
    ap.add_argument("--model", type=Path, help="a model file, loaded plainly on the CPU (a rehearsal)")  # fmt: skip
    ap.add_argument("--bundle", help="the bundle (a config's own unless given)")
    ap.add_argument("--records", type=Path, help="where --case's stamps are looked up")
    ap.add_argument("--case", action="append", default=[], metavar="NAME=BODY,OLD,NEW", help="records, or for OLD and NEW two efforts")  # fmt: skip
    ap.add_argument("--synthetic", type=int, metavar="SEED", help="draw the pieces (a model with no template)")  # fmt: skip
    ap.add_argument("--syn-head", type=int, default=40)
    ap.add_argument("--syn-body", type=int, default=90)
    ap.add_argument("--syn-turn", type=int, default=20)
    ap.add_argument(
        "--syn-differ-at",
        type=int,
        help="where the two synthetic heads differ, seven tokens (near the start unless given)",
    )
    ap.add_argument("--close-id", type=int, help="the token that closes the reasoning (a config's family names it)")  # fmt: skip
    ap.add_argument("--out", type=Path)
    ap.add_argument("--ctx", type=int, help=f"the context's cells (what the cases need, and at least {LEAST_CELLS}, unless given)")  # fmt: skip
    ap.add_argument(
        "--ubatch", type=int, help="micro-batch (a config's own unless given)"
    )
    ap.add_argument("--forced", type=int, default=64, help="tokens of REPLAY's continuation read behind every state")  # fmt: skip
    ap.add_argument(
        "--cap",
        type=int,
        default=320,
        help="the most tokens a free run or a sample writes",
    )
    ap.add_argument(
        "--states",
        default="parts",
        help="the states read: keys and groups, comma separated (parts: the thirteen; cheap: REPLAY, the splice, the splice with REPLAY's "
        "state, and the cheap states; all)",
    )
    ap.add_argument("--free", help="the states written from, greedy (every state read unless given; REPLAY always)")  # fmt: skip
    ap.add_argument("--answer", type=int, default=40, help="tokens a free run writes past its reasoning's close")  # fmt: skip
    ap.add_argument("--warm-turn", default=WARM_TURN, help="the neutral user turn the warm states are warmed by")  # fmt: skip
    ap.add_argument("--lean", type=float, help="a routing lean (NOT exact)")
    ap.add_argument("--split", action="store_true", help="run a split config on its split (refused without this): its member must be there")  # fmt: skip
    ap.add_argument("--one-by-one", action="store_true", help="a sketch's chunks a read each, the state carried by hand, as a memory that takes no jump needs (Kimi)")  # fmt: skip
    ap.add_argument("--despite-identity", action="store_true", help="read on though an identity check failed")  # fmt: skip
    ap.add_argument("--samples", type=int, default=0, help="sampled free writes a state, in place of the greedy one (LONG HISTORIES)")  # fmt: skip
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=0, help="of a sample (0: all; Qwen 3.8 is served 20)")  # fmt: skip
    ap.add_argument("--seed", type=int, default=0, help="of the samples; pairs: of the order and the ids; tally: of the bootstrap")  # fmt: skip
    ap.add_argument("--lanes", type=int, default=1, help="samples written side by side, a sequence each (`speed` says what it gives)")  # fmt: skip
    ap.add_argument("--turn-text", help="a user's message in place of the record's own next turn")  # fmt: skip
    ap.add_argument("--probe", metavar="QUESTION", help="a recall question about an early detail of the session, asked of every state")  # fmt: skip
    ap.add_argument("--expect", metavar="REGEX", help="what an answer to --probe must match")  # fmt: skip
    ap.add_argument("--probe-samples", type=int, help="samples of the recall question a state (--samples unless given)")  # fmt: skip
    ap.add_argument("--probe-cap", type=int, help="the most tokens a sample of the recall question writes (--cap unless given)")  # fmt: skip
    ap.add_argument("--lane-counts", default="1,2,3,5,1", help="speed: the counts of lanes timed, in order")  # fmt: skip
    ap.add_argument("--seconds", type=float, default=60, help="speed: on the clock, a count")  # fmt: skip
    ap.add_argument("--context-tokens", type=int, default=6000, help="pairs: the most of the session's earlier turns a pair shows")  # fmt: skip
    ap.add_argument("--expect-tokens", type=int, default=110, help="plan: reasoning tokens a greedy free run writes")  # fmt: skip
    ap.add_argument("--read-tps", type=float, help="plan: long reads (the family's, SHAPES, unless given; these three alike)")  # fmt: skip
    ap.add_argument("--short-tps", type=float, help=f"plan, sampled: reads of fewer than {SHORT_READ} tokens (50 to 250 on the cards, 2026-12-29)")  # fmt: skip
    ap.add_argument("--write-tps", type=float, help="plan: one sequence alone")  # fmt: skip
    ap.add_argument("--batch-gain", type=float, default=1.0, help="plan: how many times faster the lanes together write than one")  # fmt: skip
    a = ap.parse_args()
    a.states = tuple(x for x in a.states.split(",") if x)
    a.free = None if a.free is None else tuple(x for x in a.free.split(",") if x)
    a.lane_counts = tuple(int(x) for x in a.lane_counts.split(","))
    if a.what in ("show", "pairs", "tally"):
        if not a.out:
            ap.error("--out")
        {"show": lambda a: show(a.out), "pairs": pairs, "tally": tally}[a.what](a)
        return
    if (
        a.what == "reach"
    ):  # a sampled run's sequences and one body at a time, and not a token written
        a.samples = a.lanes = a.cap = a.forced = 1
    if bool(a.case) == (a.synthetic is not None):
        ap.error("one of --case and --synthetic")
    if bool(a.probe) != bool(a.expect):
        ap.error("--probe and --expect go together")
    own = [n for n in (a.probe_samples, a.probe_cap) if n is not None]
    if own and not a.probe:
        ap.error("--probe-samples and --probe-cap are --probe's")
    if own and min(own) < 1:
        ap.error("--probe-samples and --probe-cap are 1 or more")
    if a.probe and len(a.case) > 1:
        ap.error("--probe asks about one session: one --case")
    if a.expect:
        re.compile(a.expect)
    if a.turn_text and a.synthetic is not None and a.what != "plan":
        ap.error("--turn-text needs a model with a template")
    if (a.probe or a.turn_text) and (a.what == "speed" or not a.samples):
        ap.error("--turn-text and --probe are a sampled run's: --samples")
    if a.samples and a.free is not None:
        ap.error("--free is the greedy writes', which --samples takes the place of")
    if min(a.lanes, a.forced, a.cap, *a.lane_counts) < 1 or a.samples < 0:
        ap.error("--lanes, --lane-counts, --forced and --cap are 1 or more")
    if a.temperature <= 0 or not 0 < a.top_p <= 1:
        ap.error("--temperature is above 0 and --top-p in (0, 1]")
    if a.split and not a.config:
        ap.error("--split is a --config's")
    if a.what == "plan":
        plan(a)
        return
    if a.what in ("run", "reach") and not a.out:
        ap.error("--out")
    if bool(a.config) == bool(a.model):
        ap.error("one of --config and --model")
    if a.model and not a.bundle:
        ap.error("--bundle with --model")
    try:
        (speed if a.what == "speed" else run)(a)
    except (
        Exception
    ):  # a lost member among them: the loader's threads are not waited for
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == "__main__":
    main()
