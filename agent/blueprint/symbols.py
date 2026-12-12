"""The blueprint's symbol set and legend, shared by the Markdown, PDF and
Mermaid renderers."""

from __future__ import annotations

# Data flow
SYM_REQUIRED_INPUT = "○"
SYM_OPTIONAL_INPUT = "◑"
SYM_PUBLISHED = "●"
SYM_TERMINAL = "◆"

# Step type
SYM_INFERENCE = "▷"
SYM_ACTION = "□"
SYM_SUBFLOW = "↳"
SYM_TAIL_CALL = "⟲"
SYM_NOOP = "∅"

# Resolver
SYM_RULE = "⑂"

# Effects (Egyptian Hieroglyphs)
SYM_FILE_SYSTEM = "𓉗"
SYM_PERSIST_WRITE = "𓇴→"
SYM_PERSIST_READ = "→𓇴"
SYM_NOTES = "𓇆"
SYM_FRUSTRATION = "𓁿"
SYM_SUBPROCESS = "⌘"
SYM_INFERENCE_CALL = "⟶"

# Gates
SYM_GATE_OPEN = "𓉫"
SYM_GATE_CLOSED = "𓉪"

# A step's display category (models.action_type_for) → its symbol.
STEP_TYPE_SYMBOL: dict[str, str] = {
    "inference": SYM_INFERENCE,
    "flow": SYM_SUBFLOW,
    "noop": SYM_NOOP,
    "action": SYM_ACTION,
}

# A step's resolver type → its symbol ("none" has none).
RESOLVER_SYMBOL: dict[str, str] = {"rule": SYM_RULE}

# The legend: group heading → (symbol, name, meaning) rows.
LEGEND: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    (
        "Data Flow Symbols",
        (
            (
                SYM_REQUIRED_INPUT,
                "Required Input",
                "Data the flow cannot execute without",
            ),
            (
                SYM_OPTIONAL_INPUT,
                "Optional Input",
                "Data that enriches but isn't required",
            ),
            (SYM_PUBLISHED, "Published Output", "Context key added to accumulator"),
            (SYM_TERMINAL, "Terminal Status", "Terminal outcome of a flow"),
        ),
    ),
    (
        "Step Type Symbols",
        (
            (SYM_INFERENCE, "Inference Step", "Step that invokes LLM inference"),
            (SYM_ACTION, "Action Step", "Generic computation (registered callable)"),
            (SYM_SUBFLOW, "Sub-flow Invocation", "Delegates to a child flow"),
            (SYM_TAIL_CALL, "Tail-call", "Continues execution in another flow"),
            (SYM_NOOP, "Noop Step", "Pass-through for routing logic only"),
        ),
    ),
    (
        "Resolver Symbols",
        (
            (
                SYM_RULE,
                "Rule Resolver",
                "Deterministic condition evaluation, no inference cost",
            ),
        ),
    ),
    (
        "Effect & System Symbols",
        (
            (SYM_FILE_SYSTEM, "File System", "File read/write operations"),
            (SYM_PERSIST_WRITE, "Persistence Write", "Save to persistent state"),
            (SYM_PERSIST_READ, "Persistence Read", "Load from persistent state"),
            (SYM_NOTES, "Notes/Learnings", "Accumulated observations and learnings"),
            (SYM_FRUSTRATION, "Frustration", "Emotional weight of accumulated failure"),
            (SYM_SUBPROCESS, "Subprocess", "Terminal/shell execution"),
            (SYM_INFERENCE_CALL, "Inference Call", "Token flow to/from model"),
        ),
    ),
    (
        "Gate Symbols",
        (
            (SYM_GATE_OPEN, "Gate Open", "Checkpoint passed, path available"),
            (SYM_GATE_CLOSED, "Gate Closed", "Checkpoint failed, path blocked"),
        ),
    ),
)

# Legend groups whose symbols are hieroglyphs (the PDF sets them in the
# hieroglyph font).
HIEROGLYPH_GROUPS = frozenset({"Effect & System Symbols", "Gate Symbols"})
