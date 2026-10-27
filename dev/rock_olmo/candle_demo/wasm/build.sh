#!/bin/sh
# Build the in-browser candle backend: wasm32, SIMD128, a 4 GiB memory ceiling (the model is read into wasm memory
# once, in its quantized form), getrandom's JS backend for the tokenizer. Needs `rustup target add
# wasm32-unknown-unknown` once. Writes ../page/spectra.wasm, which build_page.py inlines into the page.
#
# candle-core 0.11.0 does not compile for wasm32 with +simd128: four f16 / bf16 vector helpers are gated on simd128
# but use the avx / neon-only CurrentCpuF16 / CurrentCpuBF16 types. The crate is copied from the cargo registry into
# vendor/ (ignored by git) with those gates narrowed to avx2 / neon, so wasm takes the scalar f16 path it would take
# without SIMD anyway; nothing this model runs is f16. Cargo.toml's [patch.crates-io] points at the copy.
set -eu
cd "$(dirname "$0")"
REG=$(ls -d "$HOME"/.cargo/registry/src/*/candle-core-0.11.0 | head -n 1)
if [ ! -f vendor/candle-core/.patched ]; then
  rm -rf vendor/candle-core
  mkdir -p vendor
  cp -r "$REG" vendor/candle-core
  rm -f vendor/candle-core/.cargo-ok vendor/candle-core/.cargo_vcs_info.json
  python3 - <<'PYEOF'
import re
p = "vendor/candle-core/src/cpu/mod.rs"
s = open(p, encoding="utf-8").read()
gate = r'#\[cfg\(any\(\n    target_feature = "neon",\n    target_feature = "avx2",\n    target_feature = "simd128"\n\)\)\]\n'
ngate = r'#\[cfg\(not\(any\(\n    target_feature = "neon",\n    target_feature = "avx2",\n    target_feature = "simd128"\n\)\)\)\]\n'
tail = r'((?:#\[inline\(always\)\]\n)?pub\(crate\) unsafe fn %s\b)'
n = 0
for fn in ("vec_add_f16", "vec_add_bf16", "vec_scalar_add_f16", "vec_scalar_add_bf16"):
    for pat, rep in ((gate + tail % fn, '#[cfg(any(target_feature = "neon", target_feature = "avx2"))]\n\\1'),
                     (ngate + tail % fn, '#[cfg(not(any(target_feature = "neon", target_feature = "avx2")))]\n\\1')):
        s, k = re.subn(pat, rep, s)
        assert k == 1, (fn, k)
        n += k
open(p, "w", encoding="utf-8").write(s)
print(f"patched {n} gates in {p}")
PYEOF
  touch vendor/candle-core/.patched
fi
export RUSTFLAGS='-C target-feature=+simd128,+bulk-memory -C link-arg=--max-memory=4294967296 --cfg getrandom_backend="custom"'
cargo build --release --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/spectra_wasm.wasm ../page/spectra.wasm
ls -la ../page/spectra.wasm
