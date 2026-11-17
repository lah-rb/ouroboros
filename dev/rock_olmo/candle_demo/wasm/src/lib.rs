//! spectra-wasm: the demo's candle backend for the browser (operator, 2026-10-27: "the candle backend packaged into
//! wasm and loaded when the page is visited"). The same qolmo2 / qnn code the server runs, behind a plain C ABI, so
//! no bindgen tooling is needed: page/wasm_engine.js instantiates the module with four imports and calls the
//! exports below. Single-threaded (no shared memory), SIMD128 when built with `+simd128`.
//!
//! Imports (`env`):
//!   read_chunk(offset: f64, ptr, len) -> len   copy `len` bytes of the model file from `offset` into wasm memory
//!   on_token(ptr, len)                          the text generated so far, after every token
//!   log(ptr, len)                               a message (panics report through it)
//!   now_ms() -> f64                             performance.now()
//! Exports:
//!   spectra_alloc(n) / spectra_free(ptr, n)     buffers the page writes into (the prompt, the stop list)
//!   spectra_load(total_len: f64) -> 0 | 1       parse the GGUF through read_chunk; 1 = error (see spectra_result)
//!   spectra_generate(prompt_ptr, prompt_len, max_new, stops_ptr, stops_len) -> 0 | 1
//!   spectra_result_ptr() / spectra_result_len() the last result as JSON ({text, n_prompt, n_gen, ms_prefill,
//!                                               ms_total, stop} as the server's api/generate), or {error}
//!   spectra_info() -> 0 | 1                     {quant, loaded} into the result
//!
//! Build: wasm/build.sh (cargo build --release --target wasm32-unknown-unknown with +simd128), then build_page.py
//! inlines the module into the page.

#[path = "../../src/qnn.rs"]
mod qnn;
#[path = "../../src/qolmo2.rs"]
mod qolmo2;

use anyhow::{anyhow, Result};
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use std::cell::RefCell;
use std::io::{Read, Seek, SeekFrom};
use tokenizers::Tokenizer;

const EOS: u32 = 100257; // <|endoftext|>
const MAX_NEW_CAP: usize = 512;

extern "C" {
    fn read_chunk(offset: f64, ptr: *mut u8, len: u32) -> u32;
    fn on_token(ptr: *const u8, len: u32);
    fn log(ptr: *const u8, len: u32);
    fn now_ms() -> f64;
}

fn js_log(s: &str) {
    unsafe { log(s.as_ptr(), s.len() as u32) }
}

/// getrandom's custom backend (both the 0.3 and 0.4 crates in the tree call this one symbol). Nothing here samples:
/// the bytes seed hash maps (ahash in the tokenizer), so a xorshift seeded from the clock is all that is needed, and
/// it keeps wasm-bindgen's JS glue out of the module.
#[no_mangle]
unsafe extern "Rust" fn __getrandom_v03_custom(dest: *mut u8, len: usize) -> Result<(), getrandom::Error> {
    static mut SEED: u64 = 0;
    if SEED == 0 {
        SEED = (now_ms().to_bits() ^ 0x9E37_79B9_7F4A_7C15) | 1;
    }
    let out = std::slice::from_raw_parts_mut(dest, len);
    for chunk in out.chunks_mut(8) {
        SEED ^= SEED << 13;
        SEED ^= SEED >> 7;
        SEED ^= SEED << 17;
        let b = SEED.to_le_bytes();
        chunk.copy_from_slice(&b[..chunk.len()]);
    }
    Ok(())
}

/// The model file, read on demand from the JavaScript side (it stays in the page's memory; nothing is copied twice).
struct JsReader {
    pos: u64,
    len: u64,
}

impl Read for JsReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let want = (buf.len() as u64).min(self.len.saturating_sub(self.pos)) as usize;
        if want == 0 {
            return Ok(0);
        }
        let got = unsafe { read_chunk(self.pos as f64, buf.as_mut_ptr(), want as u32) } as usize;
        self.pos += got as u64;
        Ok(got)
    }
}

impl Seek for JsReader {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let new = match pos {
            SeekFrom::Start(p) => p as i64,
            SeekFrom::Current(d) => self.pos as i64 + d,
            SeekFrom::End(d) => self.len as i64 + d,
        };
        if new < 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "seek before the start"));
        }
        self.pos = new as u64;
        Ok(self.pos)
    }
}

struct Loaded {
    model: qolmo2::Model,
    tok: Tokenizer,
    quant: String,
    slots: Vec<Slot>, // the prefix cache (see `generate`)
    clock: u64,
}

/// A finished generation's cached keys and values and the tokens they stand for (the prompt and every token fed
/// back). One thread computes ~10 tokens a second, so a prompt sharing a prefix with an earlier one (the talk's chain
/// asks the same block again with the name written in) runs only the tokens after the prefix. 2026-11-17.
struct Slot {
    ids: Vec<u32>,
    kv: Vec<Option<(Tensor, Tensor)>>,
    used: u64,
}
const SLOTS: usize = 6; // ~80 MB each at 300 tokens (16 layers x 2 x 2048 f32 a token)
const MIN_SLOT: usize = 48; // shorter generations are not kept
const MIN_REUSE: usize = 8; // a shorter shared prefix is not worth restoring

thread_local! {
    static STATE: RefCell<Option<Loaded>> = const { RefCell::new(None) };
    static RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn set_result(s: String) {
    RESULT.with(|r| *r.borrow_mut() = s.into_bytes());
}

fn fail(e: anyhow::Error) -> i32 {
    set_result(serde_json::json!({ "error": e.to_string() }).to_string());
    1
}

fn install_panic_hook() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        std::panic::set_hook(Box::new(|info| js_log(&format!("panic: {info}"))));
    });
}

#[no_mangle]
pub extern "C" fn spectra_alloc(n: u32) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(n as usize);
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `ptr` must come from `spectra_alloc(n)` with the same `n`.
#[no_mangle]
pub unsafe extern "C" fn spectra_free(ptr: *mut u8, n: u32) {
    drop(Vec::from_raw_parts(ptr, 0, n as usize));
}

#[no_mangle]
pub extern "C" fn spectra_result_ptr() -> *const u8 {
    RESULT.with(|r| r.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn spectra_result_len() -> u32 {
    RESULT.with(|r| r.borrow().len() as u32)
}

fn load(total_len: f64) -> Result<Loaded> {
    let mut reader = JsReader { pos: 0, len: total_len as u64 };
    let content = gguf_file::Content::read(&mut reader)?;
    let text = |k: &str| -> Result<String> {
        Ok(content.metadata.get(k).ok_or_else(|| anyhow!("no {k} in the GGUF (not made by spectra-demo quantize?)"))?.to_string()?.clone())
    };
    let cfg = qolmo2::Config::from_hf_json(&text("demo.config_json")?)?;
    let tok = Tokenizer::from_bytes(text("demo.tokenizer_json")?.as_bytes()).map_err(|e| anyhow!("tokenizer: {e}"))?;
    let quant = text("demo.quant")?;
    let vb = qnn::VarBuilder::from_content(&content, &mut reader, &Device::Cpu)?;
    let model = qolmo2::Model::new(&cfg, vb)?;
    Ok(Loaded { model, tok, quant, slots: Vec::new(), clock: 0 })
}

#[no_mangle]
pub extern "C" fn spectra_load(total_len: f64) -> i32 {
    install_panic_hook();
    match load(total_len) {
        Ok(m) => {
            let quant = m.quant.clone();
            STATE.with(|s| *s.borrow_mut() = Some(m));
            set_result(serde_json::json!({ "quant": quant, "loaded": true }).to_string());
            0
        }
        Err(e) => fail(e),
    }
}

#[no_mangle]
pub extern "C" fn spectra_info() -> i32 {
    STATE.with(|s| match &*s.borrow() {
        Some(m) => {
            set_result(serde_json::json!({ "quant": m.quant, "loaded": true }).to_string());
            0
        }
        None => {
            set_result(serde_json::json!({ "loaded": false }).to_string());
            0
        }
    })
}

fn generate(m: &mut Loaded, prompt: &str, max_new: usize, stops: &[String]) -> Result<serde_json::Value> {
    let ids = m.tok.encode(prompt, true).map_err(|e| anyhow!("encode: {e}"))?.get_ids().to_vec();
    let t0 = unsafe { now_ms() };
    // The slot sharing the longest prefix with this prompt; at least one prompt token always runs (its logits).
    let shared = |s: &Slot| s.ids.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len().saturating_sub(1));
    let best = m.slots.iter().enumerate().map(|(i, s)| (i, shared(s))).max_by_key(|&(_, n)| n);
    let reuse = match best {
        Some((i, n)) if n >= MIN_REUSE => {
            m.model.restore_cache(&m.slots[i].kv, n)?;
            n
        }
        _ => {
            m.model.clear_cache();
            0
        }
    };
    let mut next = qolmo2::argmax(&m.model.forward(&ids[reuse..], reuse)?)?;
    let ms_prefill = unsafe { now_ms() } - t0;
    let mut seen = ids.clone(); // the tokens whose keys and values are now cached
    let mut out: Vec<u32> = Vec::new();
    let mut stop = "max_new".to_string();
    let mut text = String::new();
    while out.len() < max_new {
        if next == EOS {
            stop = "eos".into();
            break;
        }
        out.push(next);
        text = m.tok.decode(&out, true).map_err(|e| anyhow!("decode: {e}"))?;
        unsafe { on_token(text.as_ptr(), text.len() as u32) };
        if let Some(s) = stops.iter().find(|s| text.contains(s.as_str())) {
            stop = format!("stop {s:?}");
            break;
        }
        if out.len() == max_new {
            break;
        }
        seen.push(next);
        next = qolmo2::argmax(&m.model.forward(&[next], ids.len() + out.len() - 1)?)?;
    }
    // Keep this cache: in place of the slot it grew from when it shares most of that slot (the same question asked
    // further on), else in a free slot or the least recently used one.
    m.clock += 1;
    if seen.len() >= MIN_SLOT {
        let slot = Slot { ids: seen, kv: m.model.cache_snapshot(), used: m.clock };
        let grew = best.filter(|&(i, n)| reuse > 0 && 2 * n >= m.slots[i].ids.len()).map(|(i, _)| i);
        match grew {
            Some(i) => m.slots[i] = slot,
            None if m.slots.len() < SLOTS => m.slots.push(slot),
            None => {
                let lru = (0..m.slots.len()).min_by_key(|&i| m.slots[i].used).unwrap();
                m.slots[lru] = slot;
            }
        }
    } else if let Some((i, _)) = best.filter(|_| reuse > 0) {
        m.slots[i].used = m.clock; // a short question that reused a slot keeps it fresh
    }
    Ok(serde_json::json!({
        "text": text, "n_prompt": ids.len(), "n_cached": reuse, "n_gen": out.len(),
        "ms_prefill": ms_prefill, "ms_total": unsafe { now_ms() } - t0, "stop": stop,
    }))
}

/// # Safety
/// The pointers must address `prompt_len` / `stops_len` bytes of UTF-8 in wasm memory (`spectra_alloc` buffers the
/// page filled). `stops` is a JSON array of strings.
#[no_mangle]
pub unsafe extern "C" fn spectra_generate(prompt_ptr: *const u8, prompt_len: u32, max_new: u32, stops_ptr: *const u8, stops_len: u32) -> i32 {
    install_panic_hook();
    let prompt = match std::str::from_utf8(std::slice::from_raw_parts(prompt_ptr, prompt_len as usize)) {
        Ok(s) => s.to_string(),
        Err(e) => return fail(anyhow!("prompt: {e}")),
    };
    let stops: Vec<String> = if stops_len == 0 {
        Vec::new()
    } else {
        match serde_json::from_slice(std::slice::from_raw_parts(stops_ptr, stops_len as usize)) {
            Ok(v) => v,
            Err(e) => return fail(anyhow!("stops: {e}")),
        }
    };
    STATE.with(|s| {
        let mut guard = s.borrow_mut();
        let Some(m) = guard.as_mut() else { return fail(anyhow!("no model loaded")) };
        match generate(m, &prompt, (max_new as usize).min(MAX_NEW_CAP), &stops) {
            Ok(v) => {
                set_result(v.to_string());
                0
            }
            Err(e) => fail(e),
        }
    })
}
