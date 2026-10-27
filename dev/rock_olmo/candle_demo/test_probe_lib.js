// node test_probe_lib.js — the page's prompt builders and scorer against the Python side.
// Every canned prompt the page can rebuild must be byte-identical, and so must every cue prompt
// (cue_probes.json). Every stored verdict in responses.jsonl -- scored by demo_scoring.py, the
// demo's accounting (2026-10-20) -- must score the same in JS: the page shows the Python verdict
// for precomputed responses and uses the JS scorer for live runs, so the two must not drift.
// (The bf16 references in probes.json were scored by the research rules and are not compared.)
const fs = require("fs");
const path = require("path");
const lib = require("./page/probe_lib.js");
const doc = JSON.parse(fs.readFileSync(path.join(__dirname, "probes.json"), "utf8"));
const gold = Object.fromEntries(doc.species.map((s) => [s.name, s]));
const byId = Object.fromEntries(doc.probes.map((p) => [p.id, { ...p, g: gold[p.species] }]));
let n = 0, bad = 0;
const fail = (msg) => { bad++; console.log("FAIL", msg); };
for (const p of doc.probes) {
  const g = gold[p.species];
  if (p.pair === "bands>name") { n++; if (lib.bandsToName(g.bands_rel) !== p.prompt) fail(`${p.id} prompt`); }
  if (p.pair === "bands+lines>name") { n++; if (lib.bandsLinesToName(g.bands_rel, g.peaks, g.temperature_k) !== p.prompt) fail(`${p.id} prompt`); }
  if (p.pair === "name>formula") { n++; if (lib.nameToFormula(g.name) !== p.prompt) fail(`${p.id} prompt`); }
}
console.log(`${n - bad}/${n} canned prompts rebuilt byte-identically in JS`);

const cueFile = path.join(__dirname, "cue_probes.json");
if (fs.existsSync(cueFile)) {
  const cues = JSON.parse(fs.readFileSync(cueFile, "utf8"));
  const cg = Object.fromEntries(cues.species.map((s) => [s.name, s]));
  let m = 0, cbad = 0;
  for (const p of cues.probes) {
    const g = cg[p.species];
    const built = p.pair === "raman>name" ? lib.ramanToName(g.bands_rel) : lib.bandsLinesToName(g.bands_rel, g.peaks, g.temperature_k);
    m++;
    if (built !== p.prompt) { cbad++; fail(`${p.id} prompt`); }
    byId[p.id] = { ...p, g };
  }
  console.log(`cue_probes.json: ${m - cbad}/${m} prompts rebuilt byte-identically in JS`);
}

const sampleFile = path.join(__dirname, "sample_probes.json");
if (fs.existsSync(sampleFile)) {
  const sdoc = JSON.parse(fs.readFileSync(sampleFile, "utf8"));
  const bySample = Object.fromEntries(sdoc.samples.map((s) => [s.id, s]));
  let m = 0, sbad = 0;
  for (const p of sdoc.probes) {
    const s = bySample[p.sample];
    const built = p.pair === "sample>phases" ? lib.samplePrompt(s.head) : lib.groupPrompt(s.head, s.phases.map((x) => x.line), p.k);
    m++;
    if (built !== p.prompt) { sbad++; fail(`${p.id} prompt`); }
    byId[p.id] = { ...p, g: s, target: "sample" };
  }
  console.log(`sample_probes.json: ${m - sbad}/${m} prompts rebuilt byte-identically in JS`);
}

const jsonl = path.join(__dirname, "responses.jsonl");
if (fs.existsSync(jsonl)) {
  let m = 0, wrong = 0;
  for (const line of fs.readFileSync(jsonl, "utf8").split(/\r?\n/)) {
    if (!line.trim()) continue;
    const o = JSON.parse(line);
    if (o.type === "meta") {  // the formula -> name scorer reads the polymorphs from the meta line, as the page does
      for (const [sp, ps] of Object.entries(o.polymorphs || {})) if (gold[sp]) gold[sp].polymorphs = ps;
      continue;
    }
    if (o.type !== "response" || !byId[o.probe]) continue;
    const p = byId[o.probe];
    m++;
    const s = lib.score(p.target, o.text, p.g, p.pair, p.k);
    if (s !== o.status) { wrong++; fail(`${o.probe} ${o.model}: js ${s} vs py ${o.status} on ${JSON.stringify(o.text.slice(0, 80))}`); }
  }
  console.log(`responses.jsonl: ${m - wrong}/${m} verdicts agree with the JS scorer`);
}
process.exit(bad ? 1 : 0);
