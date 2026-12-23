"""ouro_llama: LLMVP's own bindings to llama.cpp, through a C shim built per tree into a bundle.

    import ouro_llama as ol
    b = ol.load("fork-b11372")            # or $OURO_LLAMA_BUNDLE, or the machine's default; one bundle per process
    m = ol.Model(path, {"n_gpu_layers": -1})
    c = ol.Context(m, {"n_ctx": 8192, "flash_attn": "on"})
    batch = ol.Batch(512)

See dev/llama_bindings/PLAN.md for the design and llmvp/ouro_llama/shim/ouro_llama.h for the C contract.
"""

from ._lib import (
    CAPS,
    Bundle,
    OuroError,
    SplitLoadRefused,
    UnknownOption,
    UnsupportedOption,
    backends_root,
    load,
    loaded,
    resolve_bundle,
)
from .core import Batch, Context, DecodeAbort, Model
from .mtmd import Bitmap, Chunk, Chunks, Mtmd
from .sampling import (
    CommonSamplerType,
    CustomSampler,
    GrammarSampler,
    LogitBias,
    Sampler,
    SamplingContext,
    SamplingParams,
)

STATE_SEQ_PARTIAL = 1
STATE_SEQ_ON_DEVICE = 2

__all__ = [
    "CAPS",
    "Batch",
    "Bitmap",
    "Chunk",
    "Chunks",
    "CommonSamplerType",
    "CustomSampler",
    "GrammarSampler",
    "LogitBias",
    "Mtmd",
    "Sampler",
    "SamplingContext",
    "SamplingParams",
    "Bundle",
    "Context",
    "DecodeAbort",
    "Model",
    "OuroError",
    "STATE_SEQ_ON_DEVICE",
    "STATE_SEQ_PARTIAL",
    "SplitLoadRefused",
    "UnknownOption",
    "UnsupportedOption",
    "backends_root",
    "load",
    "loaded",
    "resolve_bundle",
]
