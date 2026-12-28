#!/usr/bin/env python3
"""Static token prefix builder — shared by the ``--prep`` CLI and the
backend's auto-build-on-load.

The static prefix (persona/SOUL.md + tools + family framing) is tokenized
with the active model's tokenizer and cached as a per-model little-endian
uint32 blob at ``config.knowledge.tokens_bin``. Because that cache is
model-specific *and* derived from on-disk inputs, it goes stale whenever
SOUL.md, the knowledge dir, or the active config change. ``cache_is_stale``
detects that by mtime, and ``static_tokens.load_static_buffer`` rebuilds
before loading — so editing the persona no longer needs a manual ``--prep``
(or, worse, silently running the model with the previous persona).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Callable

# Reporting sink: the CLI passes ``print`` for its rich output; the
# backend passes its logger. Defaults to silent so callers opt in.
Emit = Callable[[str], None]


def _silent(_msg: str) -> None:
    pass


def _resolve_persona(config, persona: str):
    """Persona → (persona_file, tokens_bin). Duck-typing tolerant: config
    doubles (tests) may lack resolve_persona — fall back to the legacy
    prompt/knowledge fields, which is also exactly the "default" persona."""
    resolver = getattr(config, "resolve_persona", None)
    if resolver is not None:
        p = resolver(persona)
        return p.persona_file, p.tokens_bin
    if persona not in ("default", None):
        raise KeyError(f"config has no personas map; unknown persona '{persona}'")
    return config.prompt.persona_file, config.knowledge.tokens_bin


def persona_source(config, persona: str = "default") -> Path | None:
    """The persona's source text file (the SOUL.md equivalent) as the config
    names it, resolved; None when the config names none.

    A CONFIGURED FILE THAT DOES NOT EXIST IS REFUSED, naming the file (owner,
    2026-12-13). Until then the head was built without the persona after a
    warning, and a cache written before the file went missing was not even
    stale (a missing input has no mtime), so the old persona kept serving.
    Checked where a head is taken into use (``load_static_buffer``) and where
    one is built, not when a config parses: most configs name files that
    exist only on the machine that serves them."""
    persona_file, _ = _resolve_persona(config, persona)
    if not persona_file:
        return None
    path = Path(persona_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"persona [{persona}]: the configured persona file {path} does not "
            "exist (prompt.persona_file, or personas.<name>.persona_file)"
        )
    return path


# tokens.bin provenance header (v1, 16 bytes): 8-byte magic, u32 n_vocab of
# the tokenizer that WROTE the ids (0 = unknown), u32 id count. Before this
# header the file was raw ids trusted by filename alone — a bin built by one
# model's tokenizer could be fed to another model across configs or machines
# with nothing to catch it until llama.cpp's own out-of-vocab error flagged
# the context (the 2026-08-15 paddle warm-up incident).
TOKENS_BIN_MAGIC = b"LLMVPTOK"
TOKENS_BIN_HEADER_LEN = 16


def write_token_file(token_ids: list[int], out_path: Path, n_vocab: int = 0) -> None:
    """Write token IDs as little-endian uint32 to ``out_path``, prefixed by
    the provenance header. ``n_vocab`` is the writing tokenizer's vocab size
    (0 when it cannot be determined)."""
    with open(out_path, "wb") as f:
        f.write(TOKENS_BIN_MAGIC)
        f.write(struct.pack("<II", int(n_vocab), len(token_ids)))
        for tid in token_ids:
            f.write(struct.pack("<I", tid))


def maybe_generate_tools_txt(knowledge_dir: Path, emit: Emit = _silent) -> None:
    """Auto-generate ``tools.txt`` from the tool registry if any are registered."""
    try:
        from tools import load_tools
        from tools.protocol import format_tool_instructions

        load_tools()

        instructions = format_tool_instructions()
        if instructions:
            out = knowledge_dir / "tools.txt"
            out.write_text(instructions, encoding="utf-8")
            emit(f"🔧 Auto-generated {out.name} ({len(instructions)} chars)")
    except Exception as exc:
        emit(f"⚠️  Could not auto-generate tools.txt: {exc}")


def static_input_paths(config, persona: str = "default") -> list[Path]:
    """On-disk inputs whose modification invalidates the token cache: the
    persona file, every file under ``knowledge/``, and the active config
    (captures family / default_effort / model-path edits). The auto-generated
    ``tools.txt`` lives under ``knowledge/`` and is covered there."""
    paths: list[Path] = []
    persona_file, _ = _resolve_persona(config, persona)
    if persona_file:
        persona_path = Path(persona_file).expanduser().resolve()
        paths.append(persona_path)
        # Images a <!-- vision --> tag names may live outside knowledge/.
        try:
            from preprocessing.head_images import image_paths

            text = persona_path.read_text(encoding="utf-8")
            paths.extend(image_paths(text, persona_path.parent))
        except OSError:
            pass
    knowledge_dir = Path("knowledge")
    if knowledge_dir.is_dir():
        paths.extend(p for p in knowledge_dir.rglob("*") if p.is_file())
    try:
        from core.config import _default_config_path

        paths.append(_default_config_path())
    except Exception:
        # Config path is best-effort; SOUL.md + knowledge are the inputs
        # that matter most and are always checked.
        pass
    # De-duplicate, keep only files that currently exist.
    unique: dict[Path, None] = {}
    for p in paths:
        try:
            if p.is_file():
                unique[p] = None
        except OSError:
            continue
    return list(unique)


def cache_is_stale(config, persona: str = "default") -> bool:
    """True if the persona's token cache is missing or older than any static
    input."""
    _, tokens_bin = _resolve_persona(config, persona)
    out = Path(tokens_bin).expanduser().resolve()
    if not out.is_file():
        return True
    try:
        with open(out, "rb") as f:
            if f.read(len(TOKENS_BIN_MAGIC)) != TOKENS_BIN_MAGIC:
                # Legacy headerless bin — no provenance to trust; rebuild.
                return True
    except OSError:
        return True
    cache_mtime = out.stat().st_mtime
    for src in static_input_paths(config, persona):
        try:
            # Strict ``>``: inputs written in the same build as the cache
            # (e.g. regenerated tools.txt) must not re-trigger a rebuild.
            if src.stat().st_mtime > cache_mtime:
                return True
        except OSError:
            continue
    return False


def tokenizer_adds_bos(metadata_add_bos: bool, spec_bos: str, template_bos) -> bool:
    """Should the TOKENIZER prepend BOS to the rendered static prefix?

    BOS OWNERSHIP (core/lifecycle.py, 2026-08-03): when the renderer already
    emitted the family's BOS as its first framing segment — the spec declares
    one and ``model.template_bos`` does not switch it off — the tokenizer must
    not add another; the GGUF's add_bos governs only prefixes rendered without
    one. This builder took add_bos from the GGUF alone until 2026-10-01, so a
    spec-BOS family on a GGUF with add_bos=true (Google's gemma-4-12b QAT)
    served every request on a DOUBLED <bos>.
    """
    rendered = bool(spec_bos) and (template_bos is None or bool(template_bos))
    return bool(metadata_add_bos) and not rendered


def build_static_tokens(
    config,
    *,
    emit: Emit = _silent,
    effort: int | None = None,
    persona: str = "default",
    bare: bool = False,
) -> list[int]:
    """Render the static prefix and tokenize it with the active model's
    tokenizer. Returns the token id list; writes nothing.

    ``bare``: the format's system block alone, no persona and no tools (the
    --skip-knowledge head, core/lifecycle.py); ``persona`` is not read and no
    tools.txt is generated.

    ``effort`` picks the head's effort point (formats/effort.py). None = the
    normal build: ``config.model.default_effort``'s point (it was
    ``thinking_mode``'s level until 2026-12-04). An int builds an
    alternate head (the reasoning HEAD-SWAP warmup pins one per distinct
    point line). Resolved against THIS config's model block, not the active
    one, so a secondary's head follows its own policy and points.

    ``persona`` selects the SOUL source: "default" = the legacy
    ``prompt.persona_file``; any other name resolves through the config's
    ``personas`` map (one pinned head a persona)."""
    from formats.effort import resolve_effort
    from formats.registry import get_renderer
    from formats.renderer import join_segments
    from inference.tokenizer import create_tokenizer, tokenize_segments
    from inference.metadata import (
        read_metadata,
        log_metadata,
        log_metadata_vs_config,
    )

    renderer = get_renderer(config.model.family)
    emit(f"📐 Format: {renderer.s.display_name} (family={config.model.family})")

    from preprocessing.head_images import (
        images_enabled,
        mark_tags,
        strip_tags,
        tokenize_with_images,
    )

    persona_text = ""
    persona_path = None if bare else persona_source(config, persona)
    if persona_path is not None:
        persona_text = persona_path.read_text(encoding="utf-8")
        emit(f"📄 Persona [{persona}]: {persona_path.name} ({len(persona_text)} chars)")
        # <!-- vision --> tags: an image slot each for a model that sees
        # (knowledge.images), gone for one that does not.
        if images_enabled(config):
            persona_text, images = mark_tags(persona_text, persona_path.parent)
            emit(f"🖼  {len(images)} image(s) for the projector")
        else:
            persona_text = strip_tags(persona_text)

    tools = ""
    if not bare:
        maybe_generate_tools_txt(Path("knowledge"), emit)
        tools_file = config.prompt.tools_file
        tools_path = Path(tools_file).expanduser().resolve() if tools_file else None
        if tools_path is not None and tools_path.is_file():
            tools = tools_path.read_text(encoding="utf-8")
            emit(f"🔧 Tools: {tools_path.name} ({len(tools)} chars)")

    # Render as (text, is_framing) segments so framing tokenizes as canonical
    # special tokens while persona/tools content stays plain text.
    _point = resolve_effort(renderer.s, effort, model_cfg=config.model)
    emit(f"🧠 Head effort: {_point.describe()}")

    def head(point, fillers: int = 0) -> list:
        return renderer.render_system_segments(
            persona=persona_text,
            effort=point,
            tools=tools,
            # Per-model BOS override (config.model.template_bos); None defers to
            # the family spec. Mistral builds disagree — see ModelConfig.
            emit_bos=config.model.template_bos,
            fillers=fillers,
        )

    # Tokenize with the BUILT config's tokenizer, never the active one: a
    # secondary model's rebuild under a different active model must not
    # stamp the active model's ids into this config's bin.
    tokenizer = create_tokenizer(config)
    padding = 0
    if config.model.reasoning_head_padding:
        padding = _head_padding(renderer.s, config.model, _point, tokenizer, head)
        emit(f"🧱 Head padding: {padding} filler(s), every effort's head one length")
    static_segments = head(_point, padding)
    emit(f"📝 Static prefix: {len(join_segments(static_segments))} chars")

    # BOS behavior is authoritative from the GGUF metadata, not config.
    metadata = read_metadata(tokenizer)
    log_metadata(metadata)
    log_metadata_vs_config(metadata)

    spec_bos = getattr(renderer.s.tokens, "bos", "")
    template_bos = config.model.template_bos
    needs_bos = tokenizer_adds_bos(metadata.add_bos, spec_bos, template_bos)
    emit(
        f"🧩 Tokenizing (add_bos={needs_bos}; GGUF add_bos={metadata.add_bos}, "
        f"spec bos={spec_bos!r}, template_bos={template_bos}) …"
    )
    return tokenize_with_images(
        tokenize_segments, tokenizer, static_segments, add_bos=needs_bos
    )


def _head_padding(schema, model_cfg, point, tokenizer, head) -> int:
    """The fillers ``point``'s head takes (formats/head_padding.py), in this
    model's vocabulary. ``head(point, n)``: its segments with n of them."""
    from formats.head_padding import PaddingRefused, fillers
    from inference.tokenizer import tokenize_segments, tokenize_text

    filler = schema.system_block.head_filler
    ends = [
        t
        for t in tokenize_text(tokenizer, filler, special=True)
        if tokenizer.token_is_eog(t)
    ]
    if ends:
        raise PaddingRefused(
            f"{schema.family}: system_block.head_filler {filler!r} is token {ends[0]}, "
            "which ends a generation in this vocabulary"
        )
    return fillers(
        schema,
        model_cfg,
        point,
        lambda p, n: len(tokenize_segments(tokenizer, head(p, n))),
    )


def _tokenizer_n_vocab(tokenizer) -> int:
    """Vocab size of a tokenizer across interfaces (0 if unknown)."""
    try:
        if hasattr(tokenizer, "n_vocab"):
            return int(tokenizer.n_vocab)
        if hasattr(tokenizer, "vocab_size"):
            return int(tokenizer.vocab_size)
    except Exception:
        pass
    return 0


def build_and_write(config, *, emit: Emit = _silent, persona: str = "default") -> Path:
    """Build the static prefix, enforce the token budget, and write the
    per-model (per-persona) cache. Returns the output path."""
    token_ids = build_static_tokens(config, emit=emit, persona=persona)

    _, tokens_bin = _resolve_persona(config, persona)
    out = Path(tokens_bin).expanduser().resolve()
    if len(token_ids) > config.knowledge.token_limit:
        raise ValueError(
            f"Token count {len(token_ids)} exceeds the "
            f"{config.knowledge.token_limit:,}-token budget."
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    from inference.tokenizer import create_tokenizer

    n_vocab = _tokenizer_n_vocab(create_tokenizer(config))
    write_token_file(token_ids, out, n_vocab=n_vocab)
    emit(f"✅ Got {len(token_ids)} tokens (n_vocab={n_vocab}) — wrote {out}")
    return out
