// The in-browser candle backend (wasm/src/lib.rs behind a plain C ABI), inlined into the page by build_page.py.
// `spectraWorkerMain` is the whole engine; the page runs it in a Web Worker made from its own source (a Blob URL,
// so an unserved page works too) and falls back to the main thread where a worker cannot be made. Messages:
//   -> {type: "init", wasm: ArrayBuffer}                      instantiate the module
//   -> {type: "load", bytes: ArrayBuffer, key, name}          parse the .gguf (read on demand, never copied twice)
//   -> {type: "generate", id, prompt, max_new, stop}          greedy decode; "token" messages stream the text
//   <- {type: "ready"} | {type: "loaded", key, name, quant, ms} | {type: "token", id, text}
//      | {type: "done", id, gen: {text, n_prompt, n_gen, ms_prefill, ms_total, stop}} | {type: "error", id?, message}
function spectraWorkerMain(postMessage, onMessage) {
  let wasm = null, memory = null, model = null;   // model: the .gguf bytes the module reads through read_chunk
  let generating = null;                           // the id whose tokens are streaming
  const utf8 = new TextDecoder(), enc = new TextEncoder();
  const bytes = (ptr, len) => new Uint8Array(memory.buffer, ptr, len);
  const text = (ptr, len) => utf8.decode(bytes(ptr, len));
  const result = () => JSON.parse(text(wasm.spectra_result_ptr(), wasm.spectra_result_len()));
  const imports = {
    env: {
      read_chunk(offset, ptr, len) {
        const o = Number(offset), n = Math.min(len, model.byteLength - o);
        if (n > 0) bytes(ptr, n).set(new Uint8Array(model, o, n));
        return n;
      },
      on_token(ptr, len) { if (generating !== null) postMessage({ type: "token", id: generating, text: text(ptr, len) }); },
      log(ptr, len) { postMessage({ type: "log", message: text(ptr, len) }); },
      now_ms() { return performance.now(); },
    },
  };
  // A string into a fresh wasm buffer: [ptr, len] (freed by the caller).
  const put = (s) => {
    const b = enc.encode(s), ptr = wasm.spectra_alloc(b.length);
    bytes(ptr, b.length).set(b);
    return [ptr, b.length];
  };
  onMessage(async (m) => {
    try {
      if (m.type === "init") {
        const { instance } = await WebAssembly.instantiate(m.wasm, imports);
        wasm = instance.exports;
        memory = wasm.memory;
        postMessage({ type: "ready" });
      } else if (m.type === "load") {
        if (!wasm) throw new Error("the engine is not initialised");
        model = m.bytes;
        const t0 = performance.now();
        if (wasm.spectra_load(model.byteLength) !== 0) { model = null; throw new Error(result().error); }
        const info = result();
        postMessage({ type: "loaded", key: m.key, name: m.name, quant: info.quant, ms: performance.now() - t0, bytes: model.byteLength, mem: memory.buffer.byteLength });
      } else if (m.type === "generate") {
        if (!wasm) throw new Error("the engine is not initialised");
        const [pp, pl] = put(m.prompt), [sp, sl] = put(JSON.stringify(m.stop || []));
        generating = m.id;
        let rc;
        try { rc = wasm.spectra_generate(pp, pl, m.max_new | 0, sp, sl); }
        finally { generating = null; wasm.spectra_free(pp, pl); wasm.spectra_free(sp, sl); }
        if (rc !== 0) throw new Error(result().error);
        postMessage({ type: "done", id: m.id, gen: result() });
      }
    } catch (e) {
      postMessage({ type: "error", id: m.id, message: String(e && e.message || e) });
    }
  });
}

// The page's side: one engine, one model at a time.
class SpectraEngine {
  constructor(wasmBytes, onEvent) {
    this.wasmBytes = wasmBytes;      // ArrayBuffer of spectra.wasm
    this.onEvent = onEvent || (() => {});
    this.ready = false;
    this.key = null;                 // the model key the loaded .gguf stands for
    this.name = null;
    this.quant = null;
    this.where = null;               // "worker" | "main"
    this.queue = Promise.resolve();  // generations run one at a time
    this.pending = new Map();        // id -> {resolve, reject, onToken}
    this.nextId = 1;
    this.worker = null;
    this.post = null;
  }
  // Start the engine: a worker when the browser allows one from a Blob, else the main thread.
  async start() {
    const handle = (m) => this.handle(m);
    try {
      const src = `(${spectraWorkerMain.toString()})((m) => postMessage(m), (f) => { onmessage = (e) => f(e.data); });`;
      const url = URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
      this.worker = new Worker(url);
      this.worker.onmessage = (e) => handle(e.data);
      this.worker.onerror = (e) => this.handle({ type: "error", message: e.message || "worker error" });
      this.post = (m, transfer) => this.worker.postMessage(m, transfer || []);
      this.where = "worker";
    } catch (e) {
      let deliver = null;
      spectraWorkerMain((m) => setTimeout(() => handle(m), 0), (f) => { deliver = f; });
      this.post = (m) => setTimeout(() => deliver(m), 0);
      this.where = "main";
    }
    const ready = new Promise((resolve, reject) => { this.onReady = resolve; this.onInitError = reject; });
    this.post({ type: "init", wasm: this.wasmBytes });
    await ready;
    this.ready = true;
    return this.where;
  }
  handle(m) {
    if (m.type === "ready") { this.onReady && this.onReady(); return; }
    if (m.type === "log") { console.log("[spectra-wasm]", m.message); this.onEvent(m); return; }
    if (m.type === "loaded") { this.key = m.key; this.name = m.name; this.quant = m.quant; this.mem = m.mem; this.onLoaded && this.onLoaded(m); this.onEvent(m); return; }
    if (m.type === "token") { const p = this.pending.get(m.id); if (p && p.onToken) p.onToken(m.text); return; }
    if (m.type === "done") { const p = this.pending.get(m.id); this.pending.delete(m.id); if (p) p.resolve(m.gen); return; }
    if (m.type === "error") {
      if (!this.ready && this.onInitError) { this.onInitError(new Error(m.message)); return; }
      if (m.id != null && this.pending.has(m.id)) { const p = this.pending.get(m.id); this.pending.delete(m.id); p.reject(new Error(m.message)); return; }
      if (this.onLoadError) { this.onLoadError(new Error(m.message)); return; }
      this.onEvent(m);
    }
  }
  // Load a .gguf (an ArrayBuffer) as model `key`. The buffer is handed to the engine and read on demand.
  async load(bytes, key, name) {
    if (!this.ready) throw new Error("the engine is not ready");
    this.key = null;
    const done = new Promise((resolve, reject) => { this.onLoaded = resolve; this.onLoadError = reject; });
    this.post({ type: "load", bytes, key, name }, [bytes]);
    const m = await done;
    this.onLoaded = this.onLoadError = null;
    return m;
  }
  // One greedy generation, queued behind any other; `onToken` gets the text so far after every token.
  generate(prompt, maxNew, stop, onToken) {
    const run = () => new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject, onToken });
      this.post({ type: "generate", id, prompt, max_new: maxNew, stop });
    });
    const p = this.queue.then(run, run);
    this.queue = p.catch(() => {});
    return p;
  }
}
