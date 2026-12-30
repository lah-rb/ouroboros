"""Shared builders for the llmvp suite (TESTING.md roadmap, 2026-07-21).

``make_config`` is the canonical minimal-valid Config builder (promoted
from test_batched_engine's local ``_cfg``); ``schema_config`` builds an
unvalidated double from the real schema (every unset field the schema's
default) for backend doubles that set only a few fields; ``installed_config`` installs
it as the process config and restores the prior one afterwards — the
pattern for API-layer tests that exercise module-level config views.
New shared fakes/fixtures go here, not in individual files.

The suite runs without the llama-cpp-python fork (2026-12-11, the fork-drop
plan's stage 2f; the fork left LLMVP itself in stage 4, the same day): every
test sees ``inference.llama_compat`` pinned to the test binding below
(``ouro_test_binding``), and a test that imports ``llama_cpp`` fails (the fork
guard, at the end of this file; no exceptions). A test that needs a real ouro
bundle runs it in a subprocess (test_ouro_llama.py, ``OURO_LLAMA_TEST_BUNDLE``).
"""

from __future__ import annotations

import asyncio
import copy
import random
import re
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple, Optional

import pytest

# The registry binds its own CONFIGS_DIR when it is first imported. Imported here, that is
# the real catalog; left to a test, the first import can happen inside a test that has
# patched core.config.CONFIGS_DIR (the hot-load path imports the registry lazily) and the
# registry then keeps that test's temporary folder for the rest of the run.
from core import model_registry  # noqa: F401
from core.config import SPLIT_LISTEN, Config, get_config, set_config
from inference import llama_compat

# ── a small GGUF with MXFP4 experts (test_single_copy.py, test_member_file.py) ──

F32, MXFP4 = 0, 39
N_EXPERT = 8


def toy_string(x: str) -> bytes:
    return struct.pack("<Q", len(x)) + x.encode()


def write_toy_gguf(
    path: Path,
    kvs: list[bytes],
    tensors: list[tuple],
    align: int = 32,
    pad: bytes = b"\0",
) -> None:
    """tensors: (name, ggml type, ne, bytes); ``pad`` fills what lies between two of them."""
    infos, data = b"", b""
    if align != 32:
        kvs = [*kvs, toy_string("general.alignment") + struct.pack("<II", 4, align)]
    for name, kind, ne, body in tensors:
        infos += toy_string(name) + struct.pack(f"<I{len(ne)}Q", len(ne), *ne)
        infos += struct.pack("<IQ", kind, len(data))
        data += body + pad * (-len(body) % align)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    head += b"".join(kvs) + infos
    path.write_bytes(head + b"\0" * (-len(head) % align) + data)


def toy_experts(
    rng: random.Random, layer: int, which: str, kind: int = MXFP4, n_ff: int = 256
) -> tuple:
    # n_ff x 32 weights an expert, the feed-forward width where each weight has it: down's rows, gate's and up's columns
    ne = (n_ff, 32, N_EXPERT) if which == "down" else (32, n_ff, N_EXPERT)
    body = b"".join(
        bytes([rng.choice((120, 121, 122))]) + rng.randbytes(16)
        for _ in range(n_ff * N_EXPERT)
    )
    return f"blk.{layer}.ffn_{which}_exps.weight", kind, ne, body


def toy_dense(rng: random.Random, name: str, n: int) -> tuple:
    return name, F32, (n,), rng.randbytes(4 * n)


def make_toy_moe(
    root: Path,
    kind: int = MXFP4,
    n_ff: int = 256,
    dense_last: bool = False,
    keys: dict | None = None,
    **layout,
) -> Path:
    """A mixture-of-experts model of a few KB in three shards, with 8 experts in each of 4 layers; layer 1 spans shards 1 and 2, layer 3 shards 2 and 3. ``dense_last``: every expert before every
    always-on tensor, as Kimi K3.1 Pro has it, so that two shards hold no always-on tensor at all. ``keys``: numbers
    under the model's own architecture.
    """
    rng = random.Random(5)
    root.mkdir(parents=True)
    e = lambda layer, which: toy_experts(rng, layer, which, kind, n_ff)  # noqa: E731
    shards = [
        [
            toy_dense(rng, "token_embd.weight", 50),
            *(e(0, w) for w in ("down", "gate", "up")),
            toy_dense(rng, "blk.0.attn_norm.weight", 7),
            e(1, "down"),
        ],
        [
            e(1, "gate"),
            e(1, "up"),
            toy_dense(rng, "blk.1.ffn_gate_inp.weight", 9),
            *(e(2, w) for w in ("down", "gate", "up")),
            e(3, "down"),
            e(3, "gate"),
        ],
        [e(3, "up"), toy_dense(rng, "output.weight", 33)],
    ]
    if dense_last:
        dense = [t for s in shards for t in s if "_exps." not in t[0]]
        shards = [[t for t in s if "_exps." in t[0]] for s in shards]
        shards[-1] += dense
    for i, tensors in enumerate(shards):
        kvs = [toy_string("split.no") + struct.pack("<IH", 2, i)]
        kvs += [toy_string("split.count") + struct.pack("<IH", 2, 3)]
        if i == 0:
            kvs += [
                toy_string("general.architecture")
                + struct.pack("<I", 8)
                + toy_string("toy")
            ]
            kvs += [
                toy_string(f"toy.{k}") + struct.pack("<II", 4, v)
                for k, v in (keys or {}).items()
            ]
        write_toy_gguf(root / f"toy-{i + 1:05d}-of-00003.gguf", kvs, tensors, **layout)
    return root / "toy-00001-of-00003.gguf"


@pytest.fixture(scope="session")
def encoder(tmp_path_factory) -> Path:
    exe = tmp_path_factory.mktemp("moe_pack") / "moe_pack"
    src = Path(__file__).resolve().parents[1] / "onboarding" / "moe_pack.cpp"
    subprocess.run(["g++", "-O1", "-std=c++17", "-o", exe, src, "-lpthread"], check=True)  # fmt: skip
    return exe


#: What cache_strategy batched (the full profile) needs on the model
#: (core/config.py's validator).
BATCHED_MODEL = {"swa_full": True}


# ── a header with experts for the tiers (test_moe_tiers.py, test_card_fit.py) ──

TIERED_EXPERTS, TIERED_USED = 32, 4
#: an expert: 3 tensors of 64 x 32 elements, MXFP4 at 17 bytes per 32
TIERED_BYTES = 3 * 64 * 32 // 32 * 17


def write_tiered_gguf(path: Path, *, layers=(1, 2), shape=(64, 32), n_expert=TIERED_EXPERTS, kind=MXFP4, biases=False, used=TIERED_USED) -> Path:  # fmt: skip
    """A header alone: nothing here reads a weight. Layer 0 is dense."""
    kv = [("general.architecture", 8, toy_string("toymoe"))] + [
        (f"toymoe.{k}", 4, struct.pack("<I", v))
        for k, v in (("block_count", 3), ("expert_count", n_expert), ("expert_used_count", used), ("embedding_length", 128))
    ]  # fmt: skip
    a, b = shape
    rows = [("blk.0.ffn_up.weight", F32, (128, 256))]
    for il in layers:
        rows += [(f"blk.{il}.ffn_{w}_exps.weight", kind, (*d, n_expert)) for w, d in (("gate", (a, b)), ("up", (a, b)), ("down", (b, a)))]  # fmt: skip
        rows += [(f"blk.{il}.ffn_down_exps.bias", F32, (a, n_expert))] if biases else []
        rows += [(f"blk.{il}.ffn_up_shexp.weight", F32, (128, 256))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(rows), len(kv))
    for k, t, v in kv:
        head += toy_string(k) + struct.pack("<I", t) + v
    for name, t, dims in rows:
        head += toy_string(name) + struct.pack(f"<I{len(dims)}Q", len(dims), *dims) + struct.pack("<IQ", t, 0)  # fmt: skip
    path.write_bytes(head + b"\0" * 64)
    return path


def slots_gib(n: float) -> float:
    """The GiB that hold ``n`` experts in each of the two layers."""
    return n * 2 * TIERED_BYTES / 1024**3


def tiered_model(gguf, host=10, card=2, prompt=3, **more) -> dict:
    return {
        "path": str(gguf), "moe_stream": True, "moe_stream_slots": card, "moe_stream_host_gib": slots_gib(host + 0.5),
        "moe_stream_prompt_slots": prompt, "ouro_env": {"LLAMA_MOE_STREAM_SKIP_WAVES": "1"}, **more,
    }  # fmt: skip


# ── Kimi K3.1 Pro's own template (test_kimi3_template_golden.py, test_head_padding_arms.py) ──

KIMI_TEMPLATE = (
    Path(__file__).resolve().parent / "fixtures" / "kimi31_chat_template.jinja"
)


def kimi_template(messages, **kw) -> str:
    import jinja2

    env = jinja2.Environment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )

    def _raise(message):
        raise jinja2.exceptions.TemplateError(message)

    env.globals["raise_exception"] = _raise
    # transformers' tojson: no HTML escaping, and it takes ensure_ascii
    return env.from_string(KIMI_TEMPLATE.read_text(encoding="utf-8")).render(
        messages=messages, add_generation_prompt=True, **kw
    )


def make_config(
    model_extra: dict | None = None,
    resources_extra: dict | None = None,
    generation_extra: dict | None = None,
) -> Config:
    """Minimal valid Config with targeted overrides per section.

    cache_strategy batched (the full profile), with the swa_full it needs
    (``model_extra`` overrides it)."""
    return Config.model_validate(
        {
            "cache_strategy": "batched",
            "app": {"host": "0.0.0.0", "port": 1, "log_level": "info"},
            "model": {
                "name": "m",
                "family": "harmony",
                "path": "/nonexistent.gguf",
                "n_ctx": 4096,
                "n_gpu_layers": 0,
                "seed": -1,
                "verbose": False,
                **BATCHED_MODEL,
                **(model_extra or {}),
            },
            "prompt": {"persona_file": "./knowledge/SOUL.md"},
            # no interaction log below: a config says which it wants
            "generation": {"token_record": False, **(generation_extra or {})},
            "knowledge": {"tokens_bin": "./data/m.tokens.bin", "token_limit": 1024},
            "resources": {
                "cpu_threads": 1,
                "max_concurrent_requests": 2,
                **(resources_extra or {}),
            },
            "logging": {"enabled": False},
        }
    )


def schema_config(sections: Any = None, **given: Any) -> Config:
    """A Config double built from the real schema without validation (pydantic
    ``model_construct``): every field a test does not set carries the schema's
    default, as on a loaded Config, so code that reads a field directly reads
    what production would. ``sections`` is an object or a dict whose
    attributes / keys are section names ("model", "resources", ...), each a
    SimpleNamespace or dict of the fields the test sets; ``given`` the same as
    keywords. A section left out is absent, as is a required field left unset
    (reading either raises AttributeError); a key that is no schema field is
    dropped. A value that is neither a SimpleNamespace nor a dict (None, a
    test's own object) is kept as it is."""
    from pydantic import BaseModel

    if sections is None:
        values: dict = {}
    elif isinstance(sections, dict):
        values = dict(sections)
    else:
        values = dict(vars(sections))
    values.update(given)
    built: dict = {}
    for name, value in values.items():
        info = Config.model_fields.get(name)
        cls = info.annotation if info is not None else None
        if isinstance(value, SimpleNamespace):
            value = dict(vars(value))
        if (
            isinstance(value, dict)
            and isinstance(cls, type)
            and issubclass(cls, BaseModel)
        ):
            value = cls.model_construct(**value)
        built[name] = value
    return Config.model_construct(**built)


# a split streamed model's raw config (test_config_split.py, test_split_link.py,
# test_split_member_lost.py)
SPLIT_LISTEN_AT = "192.0.2.10:9900"  # documentation addresses (RFC 5737)
SPLIT_MEMBER = "192.0.2.20"
SPLIT_MEMBER_MODEL = "/models/mimo/MiMo-00001-of-00007.gguf"
SPLIT = {
    "moe_stream_split": "activations",
    SPLIT_LISTEN: SPLIT_LISTEN_AT,
    "moe_stream_split_members": [SPLIT_MEMBER],
    "moe_stream_split_member_models": [SPLIT_MEMBER_MODEL],
    "moe_stream_split_placement": "./split_placements/mimo.json",
}

#: a streamed model as the split needs it (a named bundle, one stream), without the switch
SPLIT_BASE = {
    "cache_strategy": "windowed_batched",
    "model": {
        "name": "t",
        "family": "chatml",
        "path": "/tmp/t.gguf",
        "n_ctx": 4096,
        "n_gpu_layers": -1,
        "seed": -1,
        "verbose": False,
        "swa_full": False,
        "ouro_bundle": "moe-stream-ds41",
        "moe_stream": True,
        "moe_stream_slots": 12,
    },
    "prompt": {},
    "generation": {"token_record": False},
    "knowledge": {"tokens_bin": "./data/t.tokens.bin", "token_limit": 1024},
    "resources": {"cpu_threads": 2, "max_concurrent_requests": 1},
    "logging": {"enabled": False},
}


def split_raw(drop=(), resources=None, **model) -> dict:
    """The streamed config with the split's fields (SPLIT) less the keys in ``drop``, and ``model`` over them."""
    raw = copy.deepcopy(SPLIT_BASE)
    raw["model"].update(SPLIT)
    for key in drop:
        raw["model"].pop(key, None)
    raw["model"].update(model)
    raw["resources"].update(resources or {})
    return raw


class FakeTok:
    """Minimal tokenizer: maps a few marker strings to single ids.

    Promoted from test_session_framing (2026-07-25). It is the standing
    answer to "that test needs a real tokenizer" — it does not; it needs
    these four markers to resolve to stable ids.
    """

    _IDS = {
        "</think>": [99],
        "<think>\n": [88, 10],
        "<channel|>": [101],
        "<|channel|>": [200005],
    }

    def tokenize(self, b, add_special=False, parse_special=False):
        return self._IDS.get(b.decode("utf-8"), [1, 2, 3])


#: The think hold a laguna turn arms under FakeTok: FakeTok's </think> id and
#: laguna's force_open_hold_tokens (formats/laguna.yaml).
LAGUNA_THINK_HOLD = {"token_id": 99, "n": 10}


class RecordingCtx:
    """llama context double that records the seq ops performed on it.

    ``memory_can_shift`` is constructor-controlled: the reasoning strip and
    the snapshot machinery both branch on it, and a hybrid/recurrent model
    (Qwen3.5/Qwen3-Next) reports False, which must read as "skip" rather
    than "corrupt the recurrent state".
    """

    def __init__(self, can_shift: bool = True) -> None:
        self.ops: list[tuple] = []
        self._can_shift = can_shift

    def memory_can_shift(self) -> bool:
        return self._can_shift

    def memory_seq_rm(self, seq, p0, p1):
        self.ops.append(("rm", seq, p0, p1))

    def memory_seq_cp(self, src, dst, p0, p1):
        self.ops.append(("cp", src, dst, p0, p1))

    def memory_seq_add(self, seq, p0, p1, delta):
        self.ops.append(("add", seq, p0, p1, delta))


def make_instance(n_tokens: int = 8, n_ctx: int = 4096, can_shift: bool = True):
    """A llama-instance double with a recording ctx and a working ``eval``.

    ``eval`` appends to ``eval_calls`` and advances ``n_tokens`` the way the
    real one does, so truncate-and-replay arithmetic is observable.
    """
    import numpy as np
    from collections import OrderedDict
    from types import SimpleNamespace

    inst = SimpleNamespace(
        _ctx=RecordingCtx(can_shift=can_shift),
        input_ids=np.zeros(n_ctx, dtype=np.intc),
        n_tokens=n_tokens,
        _n_ctx=n_ctx,
        _snap_seqs=OrderedDict(),
        _flow_seqs=OrderedDict(),
    )
    seed = [11, 12, 13, 40, 41, 42, 43, 44][:n_tokens]
    inst.input_ids[: len(seed)] = np.array(seed, dtype=np.intc)
    inst.eval_calls = []
    inst.eval = lambda toks: (
        inst.eval_calls.append(list(toks)),
        setattr(inst, "n_tokens", inst.n_tokens + len(toks)),
    )
    return inst


class PieceModel:
    """ouro's Model as a generation loop reads it: every token detokenizes to
    the same piece."""

    def __init__(self, piece: bytes = b"x") -> None:
        self.vocab = object()
        self.piece = piece

    def detokenize(self, tokens, special=False, remove_special=False) -> bytes:
        return self.piece * len(list(tokens))


class FakeGenLlama:
    """Private-context double (the path generate_stream_sync drives) whose
    ``generate`` mirrors the binding's order.

    The binding's ``Llama.generate`` evaluates the prompt, then for each
    sampled token YIELDS it and evaluates it only when the consumer RESUMES
    the generator. A consumer that breaks after a yield (budget, stop text)
    therefore leaves the last yielded token UNEVALUATED — the KV is one short
    of the completion. The double keeps that order so the off-by-one is
    observable in tests; ``input_ids``/``n_tokens`` advance exactly as the
    real eval does.
    """

    def __init__(
        self,
        script: list[int],
        *,
        n_tokens: int = 0,
        n_ctx: int = 4096,
        piece: bytes = b"x",
    ) -> None:
        import numpy as np

        self.script = list(script)
        self.n_tokens = n_tokens
        self._n_ctx = n_ctx
        self._seed = 1234
        self.input_ids = np.zeros(n_ctx, dtype=np.intc)
        self._model = PieceModel(piece)
        self._ctx = RecordingCtx(can_shift=True)
        self._persona = "default"
        self.eval_calls: list[list[int]] = []
        self.generate_params = None

    def eval(self, toks) -> None:
        toks = [int(t) for t in toks]
        self.eval_calls.append(toks)
        self.input_ids[self.n_tokens : self.n_tokens + len(toks)] = toks
        self.n_tokens += len(toks)

    def generate(self, tokens, params):
        self.generate_params = params
        self.eval(tokens)
        for t in self.script:
            yield t
            self.eval([t])  # only on resume — the binding's yield-then-eval

    def reset(self) -> None:
        self.n_tokens = 0


def make_generate_backend(config=None):
    """A real ``LlamaCppBackend`` that never loads a model — for driving
    ``generate_stream_sync`` (the private vision path's generation) against a
    ``FakeGenLlama``. That loop keeps no token record and refuses a config
    that does not say so, so ``config`` is made to."""
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    config = config or make_config()
    config.generation.token_record = False
    backend = LlamaCppBackend(config)
    backend._resident_static_len = 0
    # initialize() opens the readiness gate; generation_guard waits on it.
    backend._ready_event.set()
    return backend


@pytest.fixture
def installed_config():
    """Install a make_config() as the process config; restore afterwards."""
    prev = getattr(get_config, "_config", None)
    cfg = make_config()
    set_config(cfg)
    yield cfg
    if prev is not None:
        set_config(prev)
    else:
        get_config._config = None


#: A whole config file, the base the inheritance and family-folder tests
#: write to disk and extend (promoted from test_config_inheritance.py,
#: 2026-12-13, B16).
BASE_CONFIG_YAML = """
cache_strategy: batched
app: {host: 0.0.0.0, port: 8008, log_level: info, cors_origins: ['*'], backend_timeout: 180}
model:
  name: base-model
  family: chatml
  path: /tmp/base.gguf
  n_ctx: 65536
  n_gpu_layers: -1
  seed: -1
  verbose: false
  thinking: false
  context_refresh_drain_s: 300
  swa_full: true
prompt: {}
generation:
  max_tokens_default: 4096
  temperature_default: 1.0
  logit_bias: {19: -100.0, 25: -100.0}
knowledge: {tokens_bin: ./data/base.tokens.bin, token_limit: 32768}
resources: {cpu_threads: 8}
logging: {enabled: true, directory: ./logs}
"""


# ── the batched engine's doubles ──────────────────────────────────────
#
# Promoted from test_batched_engine.py (2026-12-13, the test-suite audit's
# B27): a dozen files imported them from there, so an edit for one file
# changed fifteen. Widen by subclass, not by editing these.


def raw_config(model_extra=None, resources_extra=None, *, stack=True) -> dict:
    """A raw config dict naming cache_strategy batched, with the swa_full it
    needs; ``stack=False`` leaves both out (the validator's own tests). The
    dict make_config validates, for tests of the validation itself."""
    return {
        **({"cache_strategy": "batched"} if stack else {}),
        "app": {"host": "0.0.0.0", "port": 1, "log_level": "info"},
        "model": {
            "name": "m",
            "family": "harmony",
            "path": "/nonexistent.gguf",
            "n_ctx": 4096,
            "n_gpu_layers": 0,
            "seed": -1,
            "verbose": False,
            **(BATCHED_MODEL if stack else {}),
            **(model_extra or {}),
        },
        "prompt": {"persona_file": "./knowledge/SOUL.md"},
        "generation": {"token_record": False},
        "knowledge": {"tokens_bin": "./data/m.tokens.bin", "token_limit": 1024},
        "resources": {
            "cpu_threads": 1,
            "max_concurrent_requests": 2,
            **(resources_extra or {}),
        },
        "logging": {"enabled": False},
    }


def engine_options(**over):
    """EngineOptions with the config defaults (core/config.py) for the
    settings it takes from a config, serving as the primary; ``over``
    replaces any."""
    from inference.batched_engine import EngineOptions
    from inference.capacity import PRIMARY

    kw = dict(
        family="",
        count_shared_head_once=False,
        long_cycle_guard=True,
        model_name=PRIMARY,
    )
    return EngineOptions(**{**kw, **over})


class FakeCtx:
    """Records KV ops; decode returns scripted codes (default 0)."""

    def __init__(self, decode_script=None):
        self.decode_script = list(decode_script or [])
        self.decoded_batches = []  # list of row tuples per decode call
        self.seq_rm_calls = []
        self.seq_cp_calls = []
        self.seq_add_calls = []

    def decode(self, batch):
        # The engine's lazy embd batch for vision installs (the binding's
        # batch: FakeBatch under the test binding) has no .rows; record its
        # row count instead so embd decodes still register as decode calls.
        self.decoded_batches.append(
            list(batch.rows)
            if hasattr(batch, "rows")
            else [("embd", int(batch.n_tokens()))]
        )
        if self.decode_script:
            code = self.decode_script.pop(0)
            if isinstance(code, Exception):
                raise code
            return code
        return 0

    def memory_seq_rm(self, seq, p0, p1):
        self.seq_rm_calls.append((seq, p0, p1))

    def memory_seq_cp(self, src, dst, p0, p1):
        self.seq_cp_calls.append((src, dst, p0, p1))

    def memory_seq_add(self, seq, p0, p1, delta):
        self.seq_add_calls.append((seq, p0, p1, delta))

    def memory_seq_pos_max(self, seq):
        # every seq reads as empty: the engine's seq/KV agreement check passes
        # every stream (_PosCtx models a KV end)
        return -1


class RowBatch:
    """The engine's token batch as FakeCtx reads it: (token, pos, seq_ids,
    logits) rows. (The binding's own batch double is FakeBatch below.)"""

    def __init__(self):
        self.rows = []

    def reset(self):
        self.rows = []

    def add_token(self, token, pos, seq_ids, logits):
        self.rows.append((token, pos, tuple(seq_ids), bool(logits)))

    def n_tokens(self):
        return len(self.rows)


class FakeSampler:
    """Pops tokens from a script; records accepts."""

    def __init__(self, script):
        self.script = list(script)
        self.accepted = []
        self.sampled_at = []  # idx values used

    def sample(self, ctx, idx):
        self.sampled_at.append(idx)
        return self.script.pop(0)

    def accept(self, token, accept_grammar):
        self.accepted.append((token, accept_grammar))


class FakeVocab:
    """ouro's Model as the token pipeline reads it."""

    def detokenize(self, tokens, special=False, remove_special=False):
        # token N -> b"<N>"; token 999 -> invalid UTF-8 continuation byte
        out = b""
        for t in tokens:
            out += b"\xa9" if t == 999 else f"<{t}>".encode()
        return out


class FakeLlama:
    """The engine's primary: a context, a seed, a window and a vocab."""

    def __init__(self, ctx):
        self._ctx = ctx
        self._seed = 42
        self._n_ctx = 4096
        self._model = FakeVocab()


class FakeBridge:
    """A stream's output bridge, recording what it was given."""

    def __init__(self):
        self.chunks = []
        self.error = None
        self.done = False
        self.closed = False

    def emit(self, text):
        self.chunks.append(text)

    def finish(self, error=None):
        self.error = error
        self.done = True


#: The end-of-generation token of engine_with's engines.
EOG = 7777


def engine_with(
    ctx,
    *,
    samplers,
    n_batch=64,
    prefill_chunk=None,
    seats=2,
    capture_dir="/tmp/llmvp-test-captures",
):
    """A real BatchedEngine over ``ctx``: ``seats`` working seats, the default
    head [1, 2] pinned on the seq after them, each request sampled by
    ``samplers[request_id]``, EOG ending a stream, the guards off."""
    from inference.batched_engine import BatchedEngine, PersonaHead, plan_seq_map

    heads = {"default": PersonaHead(name="default", seq=seats, tokens=[1, 2])}
    eng = BatchedEngine(
        FakeLlama(ctx),
        plan_seq_map(seats, [], []),
        n_batch=n_batch,
        prefill_chunk=prefill_chunk,
        persona_heads=heads,
        capture_dir=capture_dir,
        sampler_factory=lambda req: samplers[req.request_id],
        is_eog=lambda tok: tok == EOG,
        # guards tested separately
        options=engine_options(repetition_guard=lambda: None, long_cycle_guard=False),
    )
    eng._batch = RowBatch()
    return eng


def make_slot(seq, n_tokens=2):
    """A seat holding the default head's first ``n_tokens`` tokens."""
    from inference.batched_engine import SeqSlot

    s = SeqSlot(seq=seq, _n_ctx=4096)
    s.n_tokens = n_tokens
    s.static_len = n_tokens
    s.input_ids = [1, 2][:n_tokens]
    return s


def make_request(rid, prompt, max_tokens=8, slot=None, stop_texts=None):
    """A StreamRequest at temperature 0 on ``slot`` (seat 0 by default),
    answered into a FakeBridge."""
    from inference.batched_engine import StreamRequest

    return StreamRequest(
        prompt_tokens=list(prompt),
        max_tokens=max_tokens,
        sampling_kwargs={"temp": 0.0},
        out=FakeBridge(),
        slot=slot or make_slot(0),
        stop_texts=stop_texts or [],
        request_id=rid,
    )


class FakeSpec:
    """The engine's drafter (BatchedEngine._spec): scripted drafts, one per
    stream a step, cut to the asked length; records what it was asked to
    draft and what each verify accepted."""

    enabled = True
    n_max = 3

    def __init__(self, drafts=(), covered=True, raise_on_draft=False):
        self.drafts = [list(d) for d in drafts]
        self.cov = covered
        self.raise_on_draft = raise_on_draft
        self.items = []
        self.records = []
        self.kinds = []

    def covered(self, seq, n_past):
        return self.cov

    def draft(self, items):
        if self.raise_on_draft:
            raise RuntimeError("drafter blew up")
        self.items.append(list(items))
        out = {}
        for seq, n_past, last, k in items:
            out[seq] = self.drafts.pop(0)[:k] if self.drafts else []
        return out

    def record(self, drafted, accepted, kind="default"):
        self.records.append((drafted, accepted))
        self.kinds.append(kind)


# Promoted from test_turn_checkpoint.py (2026-12-14, round 4: the session
# layer's tests drive the same cache): a unified cache by cells, and a real
# engine over it.

#: The default persona's head on a make_engine engine.
CELL_HEAD = [1, 2]


class CellCtx:
    """A unified cache by cells (test_turn_checkpoint.py's module doc).
    ``ops``: every decode (its (seq, pos) rows) and every rm / cp, in order.

    ``recurrent``: a HYBRID memory, the attention cells above and beside them
    one recurrent state a sequence, its TAIL (``tails``: the (cell, pos) rows
    the state has absorbed, in order; 2026-12-15, the stale-body splice),
    modelled on llama-memory-recurrent.cpp / llama-memory-hybrid.cpp:

      * a decode appends each row to the tail of every sequence it is
        decoded on;
      * a whole seq_cp gives the destination the source's cells and REPLACES
        its tail with the source's;
      * a ranged seq_cp gives the destination the source's cells in the range
        and the SOURCE's whole tail (the recurrent copy ignores the range).
        Only the stale-body splice's shape is allowed (a destination holding
        exactly [0, p0), the range to the end); any other partial copy fails
        the test, since nothing else on a recurrent cache is sound;
      * a whole seq_rm clears the tail; a tail cut through rows the sequence
        holds is refused (False); a FRONT seq_rm is accepted and leaves the
        tail as it was, so the state still integrates the rows whose cells
        are gone (wrong);
      * seq_pos_max is the smaller of the attention end and the tail's
        (llama_memory_hybrid::seq_pos_max): a body whose recurrent state is
        gone ends where its tail does.

    ``whole_copies``: a hybrid memory that copies whole sequences only,
    modelled on llama-memory-hybrid-idx.cpp (Kimi K3.1's: an indexer cache of
    keys beside the two, one a token on Kimi and pooled in fours on qwen4exp
    and glm5-next; 2026-12-29). Any ranged seq_cp fails the test,
    the stale-body splice's shape too: the tree aborts the process on it.

    ``seq_streams``: a cache that keeps a window stream per sequence, modelled
    on llama-kv-cache-dsv4.cpp (DeepSeek-V4; 2026-12-18). No cell is shared:

      * a decode gives every sequence of a row a cell of its own;
      * a whole seq_cp REPLACES the destination with copies of the source's
        cells, complete when it returns (the shim's seq_cp_applied, which the
        backend demands of the bundle; llama.cpp alone queues the buffers for
        the next decode);
      * the TAIL copy, seq_cp(src, dst, p0 > 0, -1) (2026-12-19, the tree's
        llama_kv_cache_dsv4::seq_cp_tail): the destination keeps what it holds
        below p0 and gets copies of the source's cells from p0 on. Only where
        memory_seq_cp_tail_ok says so: a cache built with ``tail_window`` (the
        raw window the source must reach past p0; None is a bundle without
        the copy), a destination that ends at p0 - 1. Any other ranged copy
        fails the test, as the tree aborts on it;
      * a seq_rm is whole, or a tail cut past the sequence's end; a cut
        through positions it holds, or a ranged one, is refused (False: no
        rollback ring is modelled);
      * seq_pos_min reads as seq_pos_max (the cache reports only its
        boundary, so that nothing is cut back inside the window).
    """

    def __init__(
        self,
        recurrent: bool = True,
        seq_streams: bool = False,
        tail_window: Optional[int] = None,
        whole_copies: bool = False,
    ) -> None:
        assert not (recurrent and seq_streams), "one kind of cache a test"
        assert recurrent or not whole_copies, "a hybrid memory's limit"
        assert tail_window is None or seq_streams, "the tail copy is that cache's"
        self.recurrent = recurrent
        self.seq_streams = seq_streams
        self.tail_window = tail_window
        self.whole_copies = whole_copies
        self.cells: dict = {}  # cell id -> [pos, set of seqs]
        # cell id -> the DECODED cell its bytes are (itself, or what a copy
        # between two streams copied): which decode a row came from
        self.origin: dict = {}
        self.tails: dict = {}  # seq -> ((cell, pos), ...) its state absorbed
        self._next = 0
        self.ops: list = []
        self.decode_script: list = []

    # -- what the test sets up or reads ---------------------------------
    def seed(self, seq: int, n: int) -> None:
        for pos in range(n):
            cell = self._new(pos, {seq})
            if self.recurrent:
                self.tails[seq] = self.tails.get(seq, ()) + ((cell, pos),)

    def tail(self, seq: int) -> tuple:
        """The rows ``seq``'s recurrent state absorbed, as (cell, pos)."""
        return self.tails.get(seq, ())

    def clear(self) -> None:
        """A rebuilt context: every cell and every recurrent state gone."""
        self.cells.clear()
        self.tails.clear()

    def holds(self, seq: int) -> frozenset:
        return frozenset(c for c, (_, tags) in self.cells.items() if seq in tags)

    def positions(self, seq: int) -> list:
        return sorted(pos for pos, tags in self.cells.values() if seq in tags)

    def origins(self, seq: int) -> dict:
        """pos -> the decoded cell ``seq``'s row at pos came from."""
        return {
            pos: self.origin[c] for c, (pos, tags) in self.cells.items() if seq in tags
        }

    def lose(self, seq: int, pos: int) -> None:
        """llama.cpp gave ``seq``'s cell at ``pos`` away behind the engine's back."""
        for cell in self.cells.values():
            if cell[0] == pos:
                cell[1].discard(seq)
        self._gc()

    def decoded_rows(self) -> list:
        return [op[1] for op in self.ops if op[0] == "decode"]

    def first_decode_holding(self, seq: int, pos: int) -> int:
        return next(
            i
            for i, op in enumerate(self.ops)
            if op[0] == "decode" and (seq, pos) in op[1]
        )

    # -- the context ----------------------------------------------------
    def _new(self, pos: int, tags: set, origin: Optional[int] = None) -> int:
        self.cells[self._next] = [pos, set(tags)]
        self.origin[self._next] = self._next if origin is None else origin
        self._next += 1
        return self._next - 1

    def _gc(self) -> None:
        for c in [c for c, (_, tags) in self.cells.items() if not tags]:
            del self.cells[c]
            del self.origin[c]

    def _copies(self, src: int, dst: int, lo: int) -> None:
        """Copies of ``src``'s cells from position ``lo`` on, in ``dst``'s
        own stream."""
        rows = [
            (pos, self.origin[c])
            for c, (pos, tags) in list(self.cells.items())
            if src in tags and pos >= lo
        ]
        for pos, origin in sorted(rows):
            self._new(pos, {dst}, origin)

    def _tail_ok(self, src, dst, p0) -> bool:
        if not self.seq_streams or self.tail_window is None:
            return False
        if src == dst or p0 <= 0:
            return False
        if max(self.positions(dst), default=-1) != p0 - 1:
            return False
        return max(self.positions(src), default=-1) - p0 + 1 >= self.tail_window

    def memory_seq_cp_tail_ok(self, src, dst, p0) -> bool:
        self.ops.append(("tail_ok", src, dst, p0))
        return self._tail_ok(src, dst, p0)

    def decode(self, batch) -> int:
        rows = tuple((seqs[0], pos) for _, pos, seqs, _ in batch.rows)
        self.ops.append(("decode", rows))
        code = self.decode_script.pop(0) if self.decode_script else 0
        if code == 0:
            for _, pos, seqs, _ in batch.rows:
                if self.seq_streams:
                    for q in seqs:
                        self._new(pos, {q})
                    continue
                cell = self._new(pos, set(seqs))
                if self.recurrent:
                    for q in seqs:
                        self.tails[q] = self.tails.get(q, ()) + ((cell, pos),)
        return code

    def memory_seq_rm(self, seq, p0, p1):
        self.ops.append(("rm", seq, p0, p1))
        hi = float("inf") if p1 < 0 else p1
        if self.seq_streams and (
            p1 >= 0 or (p0 > 0 and any(p >= p0 for p in self.positions(seq)))
        ):
            return False
        if self.recurrent and p0 > 0 and p1 < 0:
            if any(p >= p0 for p in self.positions(seq)):
                return False
        for pos, tags in self.cells.values():
            if p0 <= pos < hi:
                tags.discard(seq)
        self._gc()
        if self.recurrent and p0 <= 0 and (p1 < 0 or p1 > self._tail_pos(seq)):
            self.tails.pop(seq, None)  # the whole state went
        return True

    def memory_seq_cp(self, src, dst, p0, p1):
        self.ops.append(("cp", src, dst, p0, p1))
        if self.seq_streams:
            if p0 > 0 and p1 < 0 and self._tail_ok(src, dst, p0):
                self._copies(src, dst, p0)
                return
            if not (p0 <= 0 and p1 < 0):
                pytest.fail(
                    f"ranged seq_cp({src}, {dst}, {p0}, {p1}) on a cache with a "
                    "stream per sequence where its tail copy cannot run: the "
                    "tree aborts"
                )
            for tags in self.cells.values():
                tags[1].discard(dst)
            self._gc()
            self._copies(src, dst, 0)
            return
        if self.whole_copies and not (p0 <= 0 and p1 < 0):
            pytest.fail(
                f"ranged seq_cp({src}, {dst}, {p0}, {p1}) on a memory that copies "
                "whole sequences only: the tree aborts"
            )
        if self.recurrent and (p0, p1) != (-1, -1):
            splice = p0 > 0 and p1 < 0 and self.positions(dst) == list(range(p0))
            if not splice:
                pytest.fail(
                    f"partial seq_cp({src}, {dst}, {p0}, {p1}) on recurrent state"
                )
        lo, hi = max(0, p0), float("inf") if p1 < 0 else p1
        for pos, tags in self.cells.values():
            if src in tags and lo <= pos < hi:
                tags.add(dst)
        if self.recurrent:
            # the recurrent copy ignores the range: the source's tail, whole
            if src in self.tails:
                self.tails[dst] = self.tails[src]
            else:
                self.tails.pop(dst, None)

    def memory_seq_add(self, *args):
        self.ops.append(("add", *args))

    def _tail_pos(self, seq) -> int:
        tail = self.tails.get(seq, ())
        return tail[-1][1] if tail else -1

    def memory_seq_pos_max(self, seq):
        end = max(self.positions(seq), default=-1)
        if self.recurrent:
            return min(end, self._tail_pos(seq))
        return end

    def memory_seq_pos_min(self, seq):
        if self.seq_streams:
            return self.memory_seq_pos_max(seq)
        return min(self.positions(seq), default=-1)


class MropeCtx(CellCtx):
    """CellCtx under M-RoPE (llama-batch.cpp, n_pos_per_embd > 1; 2026-12-21,
    tests/test_vision_mrope_seats.py): an image's cells all sit at its first
    position (mtmd_image_tokens_get_decoder_pos, t = pos_0), and a token row of
    a sequence that holds cells must lie ABOVE the KV's last position. A batch that breaks the rule fails the test:
    llama.cpp rejects the whole batch, and every stream on the context dies."""

    def decode(self, batch) -> int:
        firsts: dict = {}
        for _, pos, seqs, _ in batch.rows:
            for q in seqs:
                firsts.setdefault(q, pos)
        for q, pos in firsts.items():
            end = self.memory_seq_pos_max(q)
            if end >= 0 and pos <= end:
                pytest.fail(f"seq {q}: a row at {pos} with its KV ending at {end}")
        return super().decode(batch)

    def decode_image(self, seq: int, pos: int, cells: int) -> None:
        """mtmd's atomic decode of an M-RoPE image: ``cells`` cells at
        ``pos``, the recurrent state (a hybrid's) absorbing each row."""
        self.ops.append(("image", seq, pos, cells))
        for _ in range(cells):
            cell = self._new(pos, {seq})
            if self.recurrent:
                self.tails[seq] = self.tails.get(seq, ()) + ((cell, pos),)


def make_engine(
    ctx,
    samplers=None,
    *,
    restricted=True,
    window=0,
    seats=2,
    prefill_chunk=None,
    spares=None,
    drafter=None,
):
    """A real BatchedEngine on ``ctx``: ``seats`` seats, the default head
    [1, 2] pinned (its cells seeded), and a spare per seat on the restricted
    profile (``spares`` False: none); ``drafter`` is handed to it as its
    drafter. The profile says a stream per sequence
    when ``ctx`` is such a cache (CellCtx.seq_streams). Returns (engine,
    seats)."""
    from inference.batched_engine import (
        BatchedEngine,
        CacheProfile,
        PersonaHead,
        SeqSlot,
        plan_seq_map,
    )

    with_spares = restricted if spares is None else spares
    seq_map = plan_seq_map(seats, [], [], spares=with_spares)
    head = PersonaHead(
        name="default", seq=seq_map.persona_seqs["default"], tokens=CELL_HEAD
    )
    ctx.seed(head.seq, len(CELL_HEAD))
    slots = [
        SeqSlot(
            seq=i,
            _n_ctx=4096,
            spare_seq=seq_map.spare_seqs[i] if with_spares else None,
        )
        for i in range(seats)
    ]
    eng = BatchedEngine(
        FakeLlama(ctx),
        seq_map,
        n_batch=64,
        prefill_chunk=prefill_chunk,
        persona_heads={"default": head},
        capture_dir="/tmp/llmvp-test-captures",
        sampler_factory=lambda req: samplers[req.request_id],
        is_eog=lambda tok: tok == EOG,
        seats=slots,
        profile=CacheProfile(
            restricted=restricted,
            recurrent=restricted and not window,
            swa_window=window,
            seq_streams=bool(getattr(ctx, "seq_streams", False)),
        ),
        options=engine_options(repetition_guard=lambda: None, long_cycle_guard=False),
        drafter=drafter,
    )
    eng._batch = RowBatch()
    for slot in slots:
        eng.prepare_seat(slot, "default")
        slot.pinned = True  # a session's seat
    return eng, slots


# Promoted from test_turn_checkpoint.py (2026-12-15, lane d-draft: the drafter's
# checkpoint tests drive the same turns): a session turn's request on a
# make_engine seat, and the turn run step by step with the spare invariant
# checked after every step.


def request(rid, prompt, slot, checkpoint_at=None, max_tokens=8):
    from inference.batched_engine import StreamRequest

    return StreamRequest(
        prompt_tokens=list(prompt),
        max_tokens=max_tokens,
        sampling_kwargs={"temp": 0.0},
        out=FakeBridge(),
        slot=slot,
        request_id=rid,
        session_mode=True,
        checkpoint_at=checkpoint_at,
    )


def spares_inside_seats(ctx, slots) -> None:
    """The invariant the pool's accounting rests on: a spare holds only cells
    its seat holds too. On a cache with a stream per sequence the spare's
    cells are copies in its own stream (outside the pool), so there it is the
    positions that must be the seat's."""
    for slot in slots:
        if slot.spare_seq is None:
            continue
        if getattr(ctx, "seq_streams", False):
            assert set(ctx.positions(slot.spare_seq)) <= set(
                ctx.positions(slot.seq)
            ), f"spare {slot.spare_seq} holds positions seat {slot.seq} does not"
            assert not ctx.holds(slot.spare_seq) & ctx.holds(slot.seq)
            continue
        assert ctx.holds(slot.spare_seq) <= ctx.holds(
            slot.seq
        ), f"spare {slot.spare_seq} holds cells seat {slot.seq} does not"


def run_turn(eng, ctx, slots, req) -> None:
    """Admit ``req`` and step until nothing is live, checking the spare
    invariant after every step."""
    eng._admit(req)
    spares_inside_seats(ctx, slots)
    while eng._has_active_streams():
        eng._step()
        spares_inside_seats(ctx, slots)


# ── the backend's seats over a recording engine ───────────────────────
#
# Promoted from test_batched_seat_release.py (2026-12-13, B27): the REAL
# backend's acquire / release / _batched_stream over an engine that records.


def seat_backend():
    """A real LlamaCppBackend that loads no model, its readiness gate open
    (backend_timeout 0.2 s, no refresh drain)."""
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(
            cpu_threads=1,
            max_concurrent_requests=2,
        ),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(
            family="harmony",
            n_ctx=4096,
            context_refresh_interval=75,
            context_refresh_seconds=1800,
            context_refresh_drain_s=0.0,
        ),
        # the schema's defaults, but for the token record: there is no vocabulary
        # here to resolve its always-recorded tokens in
        generation=SimpleNamespace(token_record=False),
    )
    be = LlamaCppBackend(schema_config(config))
    be._ready_event.set()
    return be


class SeatEngine:
    """Just enough engine surface for acquire/release/_batched_stream:
    synchronous control ops, recorded seat/cancel calls, a stream registry
    the reaper snapshots."""

    #: heads read onto a sequence (BatchedEngine.h_head_reads): none here
    h_head_reads = 0

    def __init__(self):
        head = SimpleNamespace(seq=1, n_tokens=0, tokens=[])
        self._persona_heads = {"default": head}
        self._streams = {}
        self._waiting = []  # queued admissions — their seats are LEASED
        self._join_inbox = []  # submitted, not yet taken up by the decode thread
        self.prepared = []
        self.cleared = []
        self.cancelled = []
        self.submitted = []
        # the counters health reads
        self._flow_pins = {}
        self.h_flow_builds = self.h_flow_hits = self.h_flow_evicts = 0
        self.h_decode_failures = self.h_unhealed_decode_failures = 0
        self.h_latch_heals = 0

    def control(self, fn):
        import concurrent.futures

        fut = concurrent.futures.Future()
        try:
            fut.set_result(fn())
        except BaseException as exc:  # noqa: BLE001 — surfaced via the Future
            fut.set_exception(exc)
        return fut

    def prepare_seat(self, seat, persona):
        self.prepared.append(seat.seq)
        seat.persona = persona
        seat.static_len = 0
        seat.n_tokens = 0
        seat.input_ids = []

    issue_seat = prepare_seat

    def clear_seat(self, seat):
        self.cleared.append(seat.seq)
        seat.pinned = False

    def submit(self, req):
        self.submitted.append(req)
        return "stream-1"

    def cancel(self, stream_id):
        self.cancelled.append(stream_id)


def wire_seats(be, engine, n_seats=1):
    """Give ``be`` the engine and ``n_seats`` idle seats (seqs 2..), queued."""
    import asyncio

    from inference.batched_engine import SeqSlot

    seats = [SeqSlot(seq=i + 2) for i in range(n_seats)]
    be._engine = engine
    be._engine_seats = seats
    be._pool_queue = asyncio.Queue(maxsize=max(n_seats, 2))
    for seat in seats:
        be._pool_queue.put_nowait(seat)
    return seats


# ── a session turn's format, stubbed ─────────────────────────────────
#
# Promoted 2026-12-13 (the test-suite audit's T2): five files each wrote this
# double, and seven repeated the three patches below. One place to keep in
# step with formats/renderer.py. It has no delimiter_pattern: a turn that
# needs one (session_turn_complete) widens it by subclass.


class SessionTurnRenderer:
    """A format renderer as a session turn reads it: a turn is its user text,
    with no transition, no generation prompt and no stop strings; ``think``
    is what the turn's effort resolves to."""

    def __init__(self, think: bool = True) -> None:
        self.think = think

    def for_config(self, model_cfg):
        return self  # the manager binds its backend's config (D14)

    def render_turn_transition_segments(self):
        return []

    def render_user_segments(self, prompt):
        return [(prompt, False)]

    def render_generation_prompt_segments(self, effort=None):
        return []

    def resolve(self, effort=None, reasoning=None):
        return SimpleNamespace(think=self.think)

    def prefills_think_opener(self, effort=None):
        return False

    def prefilled_content_header(self, effort=None):
        return ""

    def stop_tokens(self, mode=None):
        return []


def session_turn_stubs(monkeypatch, tokens, renderer=None):
    """Stub what a session turn tokenizes with: the family's renderer
    (``renderer``, a SessionTurnRenderer by default), the tokenizer, and every
    turn's tokens (``tokens``)."""
    import core.session_manager as sm

    renderer = renderer if renderer is not None else SessionTurnRenderer()
    monkeypatch.setattr(sm, "_get_format_renderer", lambda family: renderer)
    monkeypatch.setattr(sm, "get_cached_tokenizer", lambda: object())
    monkeypatch.setattr(sm, "tokenize_segments", lambda tok, segs: list(tokens))
    # The stub renderer has no history form (prior_answer_segments): the
    # family it stands in for keeps every turn as decoded (the session turn's
    # drop path, core/session_manager.py THE TEMPLATE'S HISTORY, is never it).
    monkeypatch.setattr(sm, "drops_prior_reasoning", lambda model_cfg: False)
    return renderer


# ── the KV pool's accounting ──────────────────────────────────────────
#
# Promoted from test_admission_pool_accounting.py (2026-12-13, the test-suite
# audit's B16): the capacity snapshot and the refusal codes are checked
# against the same live streams as admission itself.

#: The KV pool the accounting tests size against.
POOL_CELLS = 65_536


def pool_engine():
    """engine_with over a context that decodes once. Its sampler factory is
    keyed by request_id, so every id a test admits needs one: a, x, big and
    small, each long enough to drive several steps and ending on EOG (a
    natural stop is reachable as well as a budget cut)."""
    return engine_with(
        FakeCtx(decode_script=[0]),
        samplers={
            k: FakeSampler([1, 2, 3, 4, EOG]) for k in ("a", "x", "big", "small")
        },
    )


def pool_seat(seq, n_ctx=POOL_CELLS, pinned=False, n_tokens=2):
    """make_slot's seat with a window of ``n_ctx`` cells."""
    slot = make_slot(seq)
    slot._n_ctx = n_ctx
    slot.pinned = pinned
    slot.n_tokens = n_tokens
    return slot


def live_stream(eng, stream_id, seq, gen_start, budget, pinned=False):
    """Register a live stream holding `gen_start + budget` cells.

    Fields are set AFTER admission: admission itself sizes against the pool,
    so building the fixture through it would clamp the very numbers the test
    is trying to establish.
    """
    from inference.batched_engine import StreamPhase

    req = make_request(stream_id, [1], max_tokens=8, slot=pool_seat(seq, pinned=pinned))
    req._stream_id = stream_id
    eng._admit(req)
    st = eng._streams[stream_id]
    st.phase = StreamPhase.DECODING
    st.gen_start_pos = gen_start
    st.effective_max = budget
    return st


# ── the tool loops ────────────────────────────────────────────────────
#
# Promoted from test_tool_seat.py and test_tool_stream_content.py (2026-12-13,
# the test-suite audit's B16): core/inference.py's two tool loops
# (run_tool_completion, stream_tool_completion) with everything around them
# stood in. ToolStreamBackend yields scripted generations and keeps no books;
# ToolSeatEngine keeps a batched seat's books (a token is in the cache once
# the NEXT one has been sampled, and the token that stops a stream never is).

TOOL_HEAD = 4  # tokens of the tool seat's pinned head
TOOL_EOG = "eog"  # the stream ends on an end-of-generation token
TOOL_ONE = "one-token stop"  # ... on a stop string that is one token
TOOL_TWO = "two-token stop"  # ... on a stop string of two: its first is fed
TOOL_STOP_ONE, TOOL_STOP_TWO = 901, (902, 903)


def tool_pieces(text: str) -> list:
    """The chunks a scripted generation comes in: a marker whole, the rest in
    pieces of up to five characters. One chunk stands for one token."""
    return re.findall(r"<[^<>]*>|[^<]{1,5}", text)


class ToolSeat:
    """What the tool loop reads of a batched seat (SeqSlot)."""

    def __init__(self):
        self.static_len = TOOL_HEAD
        self.n_tokens = TOOL_HEAD
        self.input_ids = list(range(TOOL_HEAD))
        self.dead = False
        self._needs_context_refresh = False
        self._last_completion_tokens = None
        self._last_gen_start_pos = None
        self._last_end_reason = ""
        self.purges = []
        self.refuse_purge = False

    def purge_to(self, pos):
        self.purges.append(pos)
        if self.refuse_purge:
            self._needs_context_refresh = True
            self.n_tokens = 0
            self.input_ids = []
            return
        del self.input_ids[pos:]
        self.n_tokens = pos


class ToolSeatEngine:
    """Scripted generations on seats, with the engine's bookkeeping."""

    def __init__(self, generations, seat_type=ToolSeat):
        self.generations = list(generations)
        self.seat_type = seat_type
        self.seats = []
        self.released = []
        self.open_at_release = []  # a stream was still open on the seat
        self.rounds = []

    async def acquire_instance(self):
        self.seats.append(self.seat_type())
        return self.seats[-1]

    async def release_instance(self, instance):
        self.released.append(instance)
        self.open_at_release.append(getattr(instance, "stream_open", False))

    def tokenize(self, text, special=False):
        # One token: chatml's end of turn, and the opener of a tool's reply
        # that Inkling stops on. Every other stop is two.
        one = ("<|im_end|>", "<|message_tool|>")
        return [TOOL_STOP_ONE] if text in one else list(TOOL_STOP_TWO)

    def _begin(self, seat, prompt_tokens, static_in_prompt):
        text, ending = self.generations.pop(0)
        if static_in_prompt:
            # A full prompt is only ever given to a seat that holds its head.
            assert seat.n_tokens == seat.static_len, "full prompt on a used seat"
            dynamic = list(prompt_tokens[seat.static_len :])
        else:
            dynamic = list(prompt_tokens)
        self.rounds.append(
            {
                "static_in_prompt": static_in_prompt,
                "prompt": list(prompt_tokens),
                "read": len(dynamic),
                "cache_before": seat.n_tokens,
            }
        )
        seat.input_ids += dynamic
        seat.n_tokens += len(dynamic)
        pieces = tool_pieces(text)
        return pieces, ending, seat.n_tokens

    @staticmethod
    def _close(seat, start, written, fed, reason):
        seat.input_ids += written[:fed]
        seat.n_tokens = start + fed
        seat._last_gen_start_pos = start
        seat._last_completion_tokens = list(written)
        seat._last_end_reason = reason

    def generate_stream_async(
        self, *, instance, prompt_tokens, max_tokens, temperature, options
    ):
        seat = instance
        pieces, ending, start = self._begin(
            seat, prompt_tokens, options.static_in_prompt
        )
        close = self._close

        async def gen():
            delivered = 0
            ended = False
            seat.stream_open = True
            try:
                for piece in pieces:
                    delivered += 1  # sampled; in the cache once the next is
                    yield piece
                ended = True
            finally:
                seat.stream_open = False
                written = [1000 + n for n in range(delivered)]
                if not ended:
                    # Cut by the consumer: the last token it saw was never fed.
                    close(seat, start, written, max(delivered - 1, 0), "abandoned")
                elif ending == TOOL_EOG:
                    close(seat, start, written, delivered, "completed")
                elif ending == TOOL_ONE:
                    close(
                        seat, start, written + [TOOL_STOP_ONE], delivered, "completed"
                    )
                else:
                    close(
                        seat,
                        start,
                        written + list(TOOL_STOP_TWO),
                        delivered + 1,
                        "completed",
                    )

        return gen()

    async def generate_async(
        self, *, instance, prompt_tokens, max_tokens, temperature, options
    ):
        seat = instance
        pieces, ending, start = self._begin(
            seat, prompt_tokens, options.static_in_prompt
        )
        written = [1000 + n for n in range(len(pieces))]
        if ending == TOOL_EOG:
            self._close(seat, start, written, len(written), "completed")
        elif ending == TOOL_ONE:
            self._close(
                seat, start, written + [TOOL_STOP_ONE], len(written), "completed"
            )
        else:
            self._close(
                seat,
                start,
                written + list(TOOL_STOP_TWO),
                len(written) + 1,
                "completed",
            )
        return "".join(pieces)


def run_tool_seat(
    monkeypatch, generations, whole=False, family="chatml", engine=None, **engine_kw
):
    """Ask one question through the streaming loop, or — ``whole`` — through
    the loop behind the ``completion`` field, on a ToolSeatEngine over
    ``generations``. Returns the reader's text, the tool calls that ran, and
    the engine."""
    import asyncio

    from core import inference

    engine = engine or ToolSeatEngine(generations, **engine_kw)
    calls = prepare_tool_loop(monkeypatch, engine, family)

    async def collect():
        if whole:
            return (await inference.run_tool_completion("question")).text
        out = []
        async for text, done in inference.stream_tool_completion("question"):
            out.append(text)
        return "".join(out)

    return asyncio.run(collect()), calls, engine


def prepare_tool_loop(monkeypatch, engine, family="chatml"):
    """Stand-ins for everything around the loops; returns the list the tool
    calls are recorded in."""
    from core import inference

    cfg = schema_config(
        tools=SimpleNamespace(enabled=True, max_iterations=3),
        model=SimpleNamespace(family=family, n_ctx=10**9),
    )
    engine.config = cfg  # the backend serves under the active config
    monkeypatch.setattr(inference, "config", cfg)
    monkeypatch.setattr(
        inference, "_prefills_think", lambda effort, renderer=None: False
    )
    monkeypatch.setattr(inference, "resolve_max_tokens", lambda m, prepopulated=0: 256)
    monkeypatch.setattr(inference, "resolve_temperature", lambda t: 1.0)
    monkeypatch.setattr(
        inference.static_tokens_manager,
        "get_static_tokens",
        lambda: list(range(TOOL_HEAD)),
    )
    monkeypatch.setattr(inference, "get_cached_tokenizer", lambda: None)
    monkeypatch.setattr(
        inference,
        "_build_messages_tokens",
        lambda messages, tok, renderer=None: list(messages),
    )
    monkeypatch.setattr(
        inference,
        "_tool_result_turn_tokens",
        lambda text, tok, renderer=None: [("turn", text)],
    )
    monkeypatch.setattr(inference, "log_interaction", lambda **kw: None)

    async def get_backend(model=None):
        return engine

    monkeypatch.setattr(inference, "_get_backend", get_backend)
    calls = []

    import tools.protocol as protocol
    import tools.registry as registry

    real = registry.get_registry()

    class _Registry:
        """The real registry with a recorded, canned execute."""

        def execute(self, name, params):
            calls.append((name, params))
            return '{"dice": "D8"}'

        def __getattr__(self, attr):
            return getattr(real, attr)

    fake = _Registry()
    # protocol binds get_registry at import: patch both names, so the test does
    # not depend on which module was imported first.
    monkeypatch.setattr(registry, "get_registry", lambda: fake)
    monkeypatch.setattr(protocol, "get_registry", lambda: fake)
    return calls


class ToolStreamBackend:
    """Yields scripted generations, one per call, a few characters a chunk."""

    async def acquire_instance(self, persona=None):
        return self  # the double is its own seat

    async def release_instance(self, instance):
        pass

    def __init__(self, generations):
        self.generations = list(generations)
        self.prompts = []
        self.read = 0  # chunks the caller took, over all generations

    def generate_stream_async(
        self, *, instance, prompt_tokens, max_tokens, temperature, options
    ):
        text = self.generations.pop(0)
        self.prompts.append(prompt_tokens)

        async def gen():
            for piece in tool_pieces(text):
                self.read += 1
                yield piece

        return gen()

    async def generate_async(
        self, *, instance, prompt_tokens, max_tokens, temperature, **kw
    ):
        self.prompts.append(prompt_tokens)
        return self.generations.pop(0)


def run_tool_stream(
    monkeypatch,
    family,
    generations,
    tool_result='{"dice": "D8"}',
    whole=False,
    call_format="markup",
    heard=None,
    pieces=None,
    serving=None,
):
    """Ask one question through the streaming loop, or — ``whole`` — through
    the loop behind the ``completion`` field. Returns the reader's text, the
    tool calls that ran, and the backend. ``heard``: a list the stages of the
    streamed pair are told to (core/pair_times.py). ``serving``: the config
    the backend serves under (default: the one installed as active)."""
    import asyncio

    from core import inference
    from core.pair_times import PairTimes

    backend = ToolStreamBackend(generations)
    cfg = schema_config(
        tools=SimpleNamespace(enabled=True, max_iterations=3, call_format=call_format),
        model=SimpleNamespace(family=family, n_ctx=10**9),
    )
    backend.config = serving or cfg
    monkeypatch.setattr(inference, "config", cfg)
    monkeypatch.setattr(
        inference, "_prefills_think", lambda effort, renderer=None: False
    )
    monkeypatch.setattr(inference, "resolve_max_tokens", lambda m, prepopulated=0: 256)
    monkeypatch.setattr(inference, "resolve_temperature", lambda t: 1.0)
    monkeypatch.setattr(
        inference.static_tokens_manager, "get_static_tokens", lambda: [1]
    )
    monkeypatch.setattr(inference, "get_cached_tokenizer", lambda: None)
    monkeypatch.setattr(
        inference,
        "_build_messages_tokens",
        lambda messages, tok, renderer=None: list(messages),
    )
    monkeypatch.setattr(inference, "log_interaction", lambda **kw: None)

    async def get_backend(model=None):
        return backend

    monkeypatch.setattr(inference, "_get_backend", get_backend)
    calls = []

    import tools.protocol as protocol
    import tools.registry as registry

    real = registry.get_registry()

    class _Registry:
        """The real registry with a recorded, canned execute."""

        def execute(self, name, params):
            calls.append((name, params))
            return tool_result

        def notice_for(self, name, params):
            return f"Running {name}..."

        def __getattr__(self, attr):
            return getattr(real, attr)

    fake = _Registry()
    # Both names, as prepare_tool_loop does: a protocol first imported while
    # only the registry's name was patched kept the fake for the whole run.
    monkeypatch.setattr(registry, "get_registry", lambda: fake)
    monkeypatch.setattr(protocol, "get_registry", lambda: fake)

    async def collect():
        if whole:
            return (await inference.run_tool_completion("question")).text
        out = []
        times = None
        if heard is not None:
            times = PairTimes("question", "test")
            times.listen(lambda name, **detail: heard.append((name, detail)))
        async for text, done in inference.stream_tool_completion(
            "question", times=times
        ):
            out.append(text)
            if pieces is not None and text:
                pieces.append(text)
        return "".join(out)

    return asyncio.run(collect()), calls, backend


# ── the vision path ───────────────────────────────────────────────────
#
# Promoted from test_vision_batched_install.py (2026-12-13, the test-suite
# audit's B16): core/inference.py's vision path (_run_vision_batched) over
# fakes, for the files that check what it shares (the encoder pool, the
# phases, the generation options). The private path's rig went with that path
# (2026-12-21).


def batched_vision_rig(monkeypatch, generate, pool=None, *, max_streams=3):
    """_run_vision_batched over fakes: one seat, a no-op install, and
    ``generate(**kw)`` standing in for the engine's generation. ``pool``: the
    model's encoder pool the backend hands out (a one-copy double by
    default). ``max_streams``: the model's vision_batched_max_streams, which
    sizes its stream gate as LlamaCppBackend sizes it."""
    import asyncio
    import contextlib

    from core.config import ModelConfig
    from inference import vision_batched as vb
    from inference.vision_phases import VisionPhases

    calls = []

    class _Encoder:
        def split_prompt(self, *a):
            return SimpleNamespace(text2=[1, 2], free=lambda: None)

    class _Pool:
        marker = "<__media__>"

        async def ensure(self, model):
            return None

        @contextlib.asynccontextmanager
        async def lease(self):
            yield _Encoder()

    class _Engine:
        def control(self, fn):
            import concurrent.futures

            fut = concurrent.futures.Future()
            fut.set_result(fn())
            return fut

        def prepare_seat(self, inst, persona):
            # The head forked onto the seat: before the install (inside the
            # request's guard) and again as the scrub when the seat goes back.
            calls.append(("head" if guard["live"] else "scrub", persona))

    seat = SimpleNamespace(n_tokens=0)
    # The backend's generation guard as a refresh drain reads it: a count.
    guard = {"live": 0}

    encoders = pool if pool is not None else _Pool()

    from inference.backends.llama_cpp_backend import LlamaCppBackend

    class _Backend:
        _engine = _Engine()
        _vision_batched_stats = None  # the batched path's counters, as declared
        _vision_installing: set = set()
        # not shut down until a test sets it: the real refusal of a request
        # with no engine, and the real answer to "has it shut down"
        _shut_down = asyncio.Event()
        no_engine_error = LlamaCppBackend.no_engine_error
        has_shut_down = LlamaCppBackend.has_shut_down
        _primary_instance = SimpleNamespace(
            _model=SimpleNamespace(int={"n_embd_inp": 8}.__getitem__), n_batch=512
        )

        def __init__(self):
            # the model's own stream gate and phase record, as LlamaCppBackend
            # declares them
            self.vision_streams = asyncio.Semaphore(mcfg.vision_batched_max_streams)
            self.vision_phases = VisionPhases()

        @contextlib.asynccontextmanager
        async def generation_guard(self, *, nested: bool = False):
            guard["live"] += 1
            try:
                yield
            finally:
                guard["live"] -= 1

        async def generate_async(self, **kw):
            calls.append(("generate", guard["live"], kw["options"].nested_guard))
            return await generate(**kw)

        async def vision_encoders(self):
            await encoders.ensure(None)
            return encoders

        async def acquire_instance(self, persona=None):
            assert persona == "vision"
            return seat

        async def release_instance(self, inst):
            calls.append(("release", inst is seat))

    async def _install(*a, **k):
        calls.append(("install", guard["live"]))
        return None

    prompts = []
    real_render = vb.render_vision_prompt

    def _render(*a, **k):
        prompts.append(real_render(*a, **k))
        return prompts[-1]

    monkeypatch.setattr(vb, "install_multimodal_prefix", _install)
    monkeypatch.setattr(vb, "render_vision_prompt", _render)
    monkeypatch.setattr(
        "inference.vision_images.resolve_image_part", lambda part, roots, limit: b"png"
    )
    mcfg = ModelConfig.model_construct(
        family="muse-glimmer",
        name="muse",
        vision_image_roots=[],
        vision_batched_max_streams=max_streams,
    )
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "x"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}},
    ]}]  # fmt: skip
    return SimpleNamespace(
        backend=_Backend(), mcfg=mcfg, msgs=msgs, calls=calls, prompts=prompts
    )


# ── the test binding ──────────────────────────────────────────────────
#
# inference.llama_compat as ouro_llama serves it, with no bundle: ouro's pure-
# Python sampling types (ouro_llama/sampling.py) and fakes for everything that
# would call into the shim. Production never runs this; a test that needs the
# real shim runs a bundle in a subprocess (test_ouro_llama.py).


class FakeCustomSampler:
    """ouro's CustomSampler without the shim: keeps the callbacks it was
    armed with (the real one hands them to C)."""

    def __init__(
        self,
        apply_func,
        accept_func=None,
        reset_func=None,
        free_func=None,
        name="custom",
    ):
        if not callable(apply_func):
            raise TypeError("apply_func must be callable")
        self.apply_func = apply_func
        self.accept_func = accept_func
        self.reset_func = reset_func
        self.name = name


class FakeSamplingContext:
    """ouro's SamplingContext without the shim: the params and model it was
    built with, and the tokens accepted. It samples nothing: a test that
    decodes injects its own sampler (BatchedEngine's sampler_factory)."""

    def __init__(self, params=None, model=None):
        if model is None:
            raise RuntimeError("SamplingContext: model must not be None")
        self.params = params
        self.model = model
        self.accepted: list[int] = []

    def accept(self, token: int, accept_grammar: bool) -> None:
        self.accepted.append(int(token))

    def reset(self) -> None:
        self.accepted.clear()

    def sample(self, *args, **kwargs) -> int:
        raise NotImplementedError("the test binding samples nothing")

    def close(self) -> None:
        pass


class FakeBatch:
    """ouro's Batch without the shim: what was added since the last
    reset, as (token, pos, seq_ids, logits) rows and the embedding call."""

    def __init__(self, n_tokens: int, embd: int, n_seq_max: int) -> None:
        self.n_tokens_capacity = n_tokens
        self.embd = embd
        self.n_seq_max = n_seq_max
        self.tokens: list[tuple] = []
        self.embeddings: tuple | None = None  # (rows, positions, seq_ids, logits)

    def reset(self) -> None:
        self.tokens = []
        self.embeddings = None

    def add_token(self, token, pos, seq_ids, logits) -> int:
        self.tokens.append((int(token), int(pos), list(seq_ids), bool(logits)))
        return len(self.tokens) - 1

    def add_embeddings(self, rows, positions, seq_ids, logits) -> None:
        self.embeddings = (rows, list(positions), list(seq_ids), list(logits))

    def n_tokens(self) -> int:
        if self.embeddings is not None:
            return len(self.embeddings[1])
        return len(self.tokens)

    def close(self) -> None:
        pass


class FakeBundle:
    """The loaded bundle as LLMVP reads it: its name, manifest, log hook and
    capabilities (none unless a test puts one in ``caps``; ``asked`` records
    every question), and the split's tree commit (``commit``, ``dirty``)."""

    path = Path("test-binding")
    manifest = {"tree": "test-binding", "commit": "-", "built": "-"}

    def __init__(self) -> None:
        self.log = None
        self.caps: set[str] = set()
        self.asked: list[str] = []
        self.commit = "ab" * 20
        self.dirty = False

    def set_log(self, fn) -> None:
        self.log = fn

    def has(self, cap: str) -> bool:
        self.asked.append(cap)
        return cap in self.caps

    def split_tree_commit(self) -> tuple[str, bool]:
        return self.commit, self.dirty


class FakeSplitModel:
    """ouro's Model of a split model, its member present until ``lose()``: the
    tree's report as src/llama-moe-split.cpp writes it, with the keys health
    reads."""

    LOSS = (
        "split member 192.0.2.20:9900 lost (closed) during PING seq 5, 0.3 ms "
        "after it was sent: connection closed reading a frame header (0 of 16 bytes)"
    )

    def __init__(self) -> None:
        self._report: dict = {
            "mode": "activations",
            "member": "192.0.2.20:9900",
            "state": "ready",
            "placement_hash": "sha256:" + "22" * 32,
            "deadline_ms": 2000,
            "experts_resident": 7,
            "member_build": "a build",
            "member_device": "a device",
            "requests": 4140,
            "near_deadline": 2,
            "timeouts": 0,
            "t_remote_ms": {"p50": 0.5, "p99": 1.25, "p99_9": 2.0, "max": 3.0},
        }
        self._lost = False
        self.polls = 0
        self.follow_starts: list[int] = []

    def follow(self) -> dict:
        """The member's set follows the session from here: the report's block,
        as dev/moe_stream/split/FOLLOW.md states it. Returned."""
        block = {
            "every": 16,
            "prior_sha256": "sha256:" + "33" * 32,
            "sequence": 2,
            "tokens": 640,
            "moved_now": 31,
            "swaps": 120,
            "commits": 38,
            "starts": 3,
            "switches": 1,
            "rewinds": 2,
            "wait_ms_total": 41.5,
            "wait_ms_max": 6.25,
            "member_read_ms": 910.75,
        }
        self._report["follow"] = block
        return block

    def split_follow_start(self, seq_id: int) -> None:
        self.follow_starts.append(seq_id)

    def lose(self, state: str = "lost") -> None:
        self._report["state"] = state
        self._report["failure"] = {"kind": "closed", "text": self.LOSS}
        self._lost = True

    def split_lost(self) -> bool:
        self.polls += 1
        return self._lost

    def split_report(self) -> dict:
        return dict(self._report)


class NoModelLlama:
    """``llama_class()`` and ouro's ``Model`` under the test binding: a load
    fails as ouro's does when it cannot load (the suite loads no model)."""

    def __init__(self, model_path: str = "", *args, **kwargs) -> None:
        from ouro_llama import OuroError

        raise OuroError(f"test binding: the llmvp suite loads no model ({model_path})")


class OuroTestBinding:
    """What ``ouro_test_binding`` pins. ``eog`` is the end-of-generation hook:
    set it (token -> bool) where a test's model double has no
    ``token_is_eog``."""

    def __init__(self) -> None:
        from ouro_llama import sampling as ol_sampling

        self.bundle = FakeBundle()
        self.eog = None
        self.batches: list[FakeBatch] = []
        self.module = SimpleNamespace(
            SamplingParams=ol_sampling.SamplingParams,
            CommonSamplerType=ol_sampling.CommonSamplerType,
            LogitBias=ol_sampling.LogitBias,
            SamplingContext=FakeSamplingContext,
            CustomSampler=FakeCustomSampler,
            Model=NoModelLlama,
            load=lambda bundle=None: self.bundle,
            loaded=lambda: self.bundle,
        )

    def make_batch(self, n_tokens: int, embd: int, n_seq_max: int) -> FakeBatch:
        batch = FakeBatch(n_tokens, embd, n_seq_max)
        self.batches.append(batch)
        return batch

    def is_eog(self, model, token: int) -> bool:
        if self.eog is not None:
            return bool(self.eog(int(token)))
        return bool(model.token_is_eog(int(token)))


# THE SUITE NEVER RUNS UNDER A CONFIG IT DID NOT CHOOSE. load_config installs
# whatever it loads as the process config, and until 2026-12-29 core.config
# loaded the operator's active config (active_config.txt) at import. So a test
# that installed no config of its own ran under the model the operator was
# serving, or under the last config an earlier test happened to load: its result could change
# with the pointer or with test order, and with logging on by default its
# completions were appended to the log directory of the checkout, which is the
# operator's interaction log (found 2026-12-13: four records per run from
# test_raw_completion_reasoning.py). Every test starts from the minimal test
# config (logging off); one that needs another installs it
# (``installed_config``, ``set_config``, ``load_config``) and it lasts for
# that test.
set_config(make_config())


@pytest.fixture(autouse=True)
def the_pointer_is_the_tests_own(monkeypatch, tmp_path):
    """No test reads or writes the machine's llmvp/active_config.txt: every
    test starts on a machine that names no model (2026-12-29), and one that
    wants a pointer writes this one."""
    monkeypatch.setattr("core.config.POINTER_FILE", tmp_path / "active_config.txt")


@pytest.fixture(autouse=True)
def the_process_config_is_the_tests_own():
    set_config(make_config())
    yield
    set_config(make_config())


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "real_binding_seam: run with inference.llama_compat unpinned (the "
        "binding-latch tests; they must not reach a binding's objects)",
    )


@pytest.fixture(autouse=True)
def ouro_test_binding(request, monkeypatch):
    """Pin inference.llama_compat to the test binding: the process's binding
    latched (ouro, no bundle) whatever config is installed, ouro_module() ->
    OuroTestBinding.module, and llama_class / make_batch / is_eog, which reach
    the shim without going through ouro_module(), to the fakes above."""
    if request.node.get_closest_marker("real_binding_seam"):
        yield None
        return
    binding = OuroTestBinding()
    monkeypatch.setattr(llama_compat, "_bundle_fixed", True)
    monkeypatch.setattr(llama_compat, "_bundle", None)
    monkeypatch.setattr(llama_compat, "_configured", lambda: None)
    monkeypatch.setattr(llama_compat, "ouro_module", lambda: binding.module)
    monkeypatch.setattr(llama_compat, "llama_class", lambda: NoModelLlama)
    monkeypatch.setattr(llama_compat, "make_batch", binding.make_batch)
    monkeypatch.setattr(llama_compat, "is_eog", binding.is_eog)
    yield binding


# ── the fork guard ────────────────────────────────────────────────────
#
# A test (or the collection of a test file) that imports llama_cpp fails, and
# its report names it. No file is exempt since 2026-12-11 (stage 4 of the
# fork-drop plan: the fork left LLMVP; test_no_fork_import.py scans the
# source for the statement itself). The fork's modules are held out of
# sys.modules after a failure, so an import anywhere else is still seen.

_held_fork: dict = {}


def _fork_modules() -> list[str]:
    """The fork's modules actually loaded (a None entry blocks an import: it
    is not one)."""
    return [
        n
        for n, m in list(sys.modules.items())
        if m is not None and (n == "llama_cpp" or n.startswith("llama_cpp."))
    ]


def _hold_fork() -> None:
    for name in _fork_modules():
        _held_fork.setdefault(name, sys.modules.pop(name))


_FORK_HINT = (
    "LLMVP's tests run without the llama-cpp-python fork (it left LLMVP on "
    "2026-12-11): use the ouro_test_binding fixture (tests/conftest.py), or a "
    "subprocess for a real bundle"
)


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    if not _fork_modules():
        return
    _hold_fork()
    report = outcome.get_result()
    report.outcome = "failed"
    report.longrepr = f"collecting {collector.nodeid} imported llama_cpp. {_FORK_HINT}."


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    if call.when != "teardown" or not _fork_modules():
        return
    _hold_fork()
    report = outcome.get_result()
    report.outcome = "failed"
    report.longrepr = f"{item.nodeid} imported llama_cpp. {_FORK_HINT}."


def pytest_sessionfinish(session, exitstatus):
    if _fork_modules():  # imported outside every test and every collection
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(
                f"llama_cpp was imported outside any test: {_fork_modules()[:5]}",
                red=True,
            )


# ── a session on a real engine over a cell cache ──────────────────────
#
# Promoted from test_session_history_form.py (2026-12-15) for the head swap's
# sessions on the restricted profile (test_hybrid_head_swap.py): a tokenizer
# double, the engine's control ops run inline, and the Rig that drives the
# real session manager and backend over make_engine.

_SPECIAL_TOKEN = re.compile(r"<[^<>\n]{1,48}>")


class TextTok:
    """A tokenizer double: plain text is one id per character; with special
    parsing, every angle-bracket token is one id of its own (from 1,000,000
    up). ``detokenize`` reverses both."""

    def __init__(self) -> None:
        self.ids: dict = {}
        self.names: dict = {}

    def _special(self, text: str) -> int:
        if text not in self.ids:
            self.ids[text] = 1_000_000 + len(self.ids)
            self.names[self.ids[text]] = text
        return self.ids[text]

    def tokenize(self, b, add_special=False, parse_special=False):
        text = b.decode("utf-8")
        if not parse_special:
            return [ord(c) for c in text]
        out: list = []
        at = 0
        for m in _SPECIAL_TOKEN.finditer(text):
            out += [ord(c) for c in text[at : m.start()]]
            out.append(self._special(m.group()))
            at = m.end()
        return out + [ord(c) for c in text[at:]]

    def detokenize(self, tokens, special=False, remove_special=False) -> bytes:
        return "".join(self.names.get(t) or chr(t) for t in tokens).encode()

    def says(self, text: str) -> list:
        """The model's tokens for ``text``: its markers are special tokens."""
        return self.tokenize(text.encode(), parse_special=True)

    def text(self, tokens) -> str:
        return self.detokenize(tokens).decode()


def inline_control(fn):
    """BatchedEngine.control run inline: ``fn`` now, its result in a Future."""
    import concurrent.futures

    fut: concurrent.futures.Future = concurrent.futures.Future()
    fut.set_result(fn())
    return fut


class Kept(NamedTuple):
    """A turn the session keeps as decoded (a config that keeps its
    unreasoned turns, and the FSM found no reasoning in it): its prompt, the
    effort its generation prompt was rendered at, and what the model wrote."""

    prompt: str
    effort: int
    text: str


class Rig:
    """One session seat on a real engine (``resident`` False: the restricted
    profile, a recurrent cache and the seat's spare; True: the full profile,
    where the seat stays live between turns), the real backend's session
    surface, and a generation that runs the engine's stream to its end."""

    def __init__(
        self, family, *, resident, thinking_available=True, unreasoned_turns="template"
    ):
        from core.session_manager import SessionManager
        from formats.registry import get_renderer

        self.tok = TextTok()
        self.ctx = CellCtx(recurrent=not resident)
        self.eng, slots = make_engine(self.ctx, restricted=not resident, seats=1)
        self.eng.control = inline_control
        self.eng._llama._model = self.tok
        self.seat = slots[0]
        b = seat_backend()
        b.config.model.family = family
        b.config.model.thinking_available = thinking_available
        b.config.model.unreasoned_turns = unreasoned_turns
        b._engine = self.eng
        b._resident_active = resident
        self.released: list = []

        async def acquire(persona=None):
            return self.seat

        async def release(inst):
            self.released.append(inst)

        b.acquire_instance = acquire
        b.release_instance = release
        b.generate_stream_async = self.generate
        self.backend = b
        self.mgr = SessionManager(b)
        self.renderer = get_renderer(family).for_config(b.config.model)
        self.scripts: list = []  # what the model writes, one text per stream
        self.submitted: list = []  # (seat position, prompt, checkpoint_at)
        self.after_stream = None  # run once, when the next stream has ended
        self.degenerate = False  # the next stream ends degenerate

    async def generate(
        self, *, instance, prompt_tokens, max_tokens, temperature, options
    ):
        from inference.batched_engine import StreamRequest
        from inference.repetition import DegenerateGenerationError

        sampler = FakeSampler(self.tok.says(self.scripts.pop(0)) + [EOG])
        self.eng._sampler_factory = lambda req: sampler
        self.submitted.append(
            (int(instance.n_tokens), list(prompt_tokens), options.checkpoint_at)
        )
        req = StreamRequest(
            prompt_tokens=list(prompt_tokens),
            max_tokens=max_tokens,
            sampling_kwargs={"temp": 0.0},
            out=FakeBridge(),
            slot=instance,
            stop_texts=list(options.stop_texts or ()),
            session_mode=True,
            request_id="turn",
            checkpoint_at=options.checkpoint_at,
        )
        self.eng._admit(req)
        while self.eng._has_active_streams():
            self.eng._step()
        if req.out.error is not None:
            raise req.out.error
        if self.after_stream is not None:
            hook, self.after_stream = self.after_stream, None
            hook()
        if self.degenerate:
            self.degenerate = False
            raise DegenerateGenerationError("test: a degenerate turn")
        for chunk in req.out.chunks:
            yield chunk

    # -- driving -------------------------------------------------------
    def start(self) -> str:
        async def run():
            sid = (await self.mgr.start_session()).session_id
            for task in self.mgr._expiry_tasks.values():
                task.cancel()
            return sid

        return asyncio.run(run())

    def turn(self, sid, prompt, text, effort=100, max_tokens=64):
        self.scripts.append(text)

        async def run():
            return [
                c
                async for c in self.mgr.session_turn(
                    sid, prompt, max_tokens, 0.7, effort=effort
                )
            ]

        return "".join(asyncio.run(run()))

    def complete(self, sid, prompt, *texts, effort=100):
        self.scripts.extend(texts)
        return asyncio.run(
            self.mgr.session_turn_complete(sid, prompt, 64, 0.7, effort=effort)
        )

    def abandon(self, sid, prompt, text, effort=100):
        """A turn whose consumer walks away after its first chunk."""
        self.scripts.append(text)

        async def run():
            agen = self.mgr.session_turn(sid, prompt, 64, 0.7, effort=effort)
            await agen.__anext__()
            await agen.aclose()

        asyncio.run(run())

    def rebuild(self):
        """A context rebuild: every cell goes, the heads are pinned again."""
        head = self.eng._persona_heads["default"]
        self.ctx.clear()
        self.ctx.seed(head.seq, len(CELL_HEAD))
        self.eng.repin(dict(self.eng._persona_heads), dict(self.eng._reasoning_heads))
        self.eng._batch = RowBatch()  # the rebuilt context's batch, as CellCtx reads it

    # -- what the template writes ---------------------------------------
    def history_form(self, turns) -> list:
        """The conversation's history form, ``turns`` (prompt, content): every
        turn's transition, user message and earlier-answer form
        (prior_answer_segments), tokenized segment by segment. A turn given
        as ``Kept`` holds its generation prompt and the model's tokens
        instead."""
        from inference.tokenizer import tokenize_segments

        out: list = []
        for i, turn in enumerate(turns):
            segs = self.renderer.render_turn_transition_segments() if i else []
            segs += self.renderer.render_user_segments(turn[0])
            if isinstance(turn, Kept):
                segs += self.renderer.render_generation_prompt_segments(turn.effort)
                out += tokenize_segments(self.tok, segs) + self.tok.says(turn.text)
            else:
                segs += self.renderer.prior_answer_segments(turn[1])
                out += tokenize_segments(self.tok, segs)
        return out

    def turn_tokens(self, prompt, effort, *, first) -> list:
        from inference.tokenizer import tokenize_segments

        segs = [] if first else self.renderer.render_turn_transition_segments()
        segs += self.renderer.render_user_segments(prompt)
        segs += self.renderer.render_generation_prompt_segments(effort)
        return tokenize_segments(self.tok, segs)

    def boundary(self, prompt, effort, *, first) -> int:
        """b_turn: the turn's tokens up to its generation prompt, and the
        family's boundary inside it."""
        from core.session_manager import answer_boundary
        from inference.tokenizer import tokenize_segments

        gp = tokenize_segments(
            self.tok, self.renderer.render_generation_prompt_segments(effort)
        )
        return (
            len(self.turn_tokens(prompt, effort, first=first))
            - len(gp)
            + answer_boundary(self.renderer, self.tok)
        )

    def replay(self, content) -> list:
        from core.session_manager import answer_boundary, answer_replay

        return answer_replay(
            self.renderer, self.tok, content, answer_boundary(self.renderer, self.tok)
        )

    def seat_tokens(self) -> list:
        return list(self.seat.input_ids[self.seat.static_len : self.seat.n_tokens])

    def held(self, sid) -> list:
        """What the session holds past its head: the seat's tokens, then the
        replay a resident session has pending."""
        sess = self.mgr._sessions[sid]
        if not self.backend._resident_active:
            return list(sess.token_history)
        assert sess.replay_at in (None, self.seat.n_tokens)
        pending = sess.token_history if sess.kv_dirty else []
        return self.seat_tokens() + list(pending)

    def restores(self) -> int:
        """The spare's sequence copied back onto the seat, so far."""
        seat = self.seat
        return self.ctx.ops.count(("cp", seat.spare_seq, seat.seq, -1, -1))


# ── the machine a KV preflight reads (test_context_split.py, test_moe_tiers.py) ──

#: What a card machine's bundle enumerates (resident_models.gpu_devices): (name, total GiB, free GiB).
TWO_3090S = [("CUDA0", 23.5, 23.0), ("CUDA1", 23.5, 23.5)]


def machine_with(monkeypatch, *, physical_gb, cards=(), unified=False):
    """The platform facts the preflight reads: host RAM (decimal GB), unified
    memory or not, and the cards the bundle enumerates. Returns the list each
    reading of the cards appends to. Nothing is hot (factory.get_backend):
    the primary's own boot."""
    from core import resident_models
    from inference.backends import factory, llama_cpp_backend

    table = [
        {
            "index": i,
            "name": name,
            "total_bytes": int(total * 1024**3),
            "free_bytes": int(free * 1024**3),
        }
        for i, (name, total, free) in enumerate(cards)
    ]
    reads: list = []

    def gpu_devices():
        reads.append(len(table))
        return [dict(d) for d in table]

    monkeypatch.setattr(llama_cpp_backend, "_physical_memory_gb", lambda: physical_gb)
    monkeypatch.setattr(resident_models, "is_unified_memory", lambda: unified)
    monkeypatch.setattr(resident_models, "gpu_devices", gpu_devices)
    monkeypatch.setattr(factory, "get_backend", lambda: None)
    return reads
