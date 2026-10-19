// node test_probe_lib.js — the page's prompt builders and scorers against the Python probes.
// Every canned prompt the page can rebuild must be byte-identical, and every stored verdict
// (bf16 reference and any recorded quantized run) must score the same in JS.
// If responses.jsonl exists, its verdicts are compared too; a disagreement there is reported
// as a WARN, not a failure: the page shows the Python verdict for precomputed responses and
// uses the JS scorer only for live runs.
const fs = require("fs");
const path = require("path");
const lib = require("./page/probe_lib.js");
const doc = JSON.parse(fs.readFileSync(path.join(__dirname, "probes.json"), "utf8"));
const gold = Object.fromEntries(doc.species.map((s) => [s.name, s]));
let n = 0, bad = 0;
const fail = (msg) => { bad++; console.log("FAIL", msg); };
for (const p of doc.probes) {
  const g = gold[p.species];
  if (p.pair === "bands>name") { n++; if (lib.bandsToName(g.bands) !== p.prompt) fail(`${p.id} prompt`); }
  if (p.pair === "name>formula") { n++; if (lib.nameToFormula(g.name) !== p.prompt) fail(`${p.id} prompt`); }
  for (const [src, runs] of [["reference", p.reference], ["recorded", p.recorded || {}]]) {
    for (const [model, r] of Object.entries(runs)) {
      n++;
      const s = lib.score(p.target, r.text, g);
      if (s !== r.status) fail(`${p.id} ${src}/${model}: js ${s} vs py ${r.status} on ${JSON.stringify(r.text.slice(0, 60))}`);
    }
  }
}
console.log(`${n - bad}/${n} checks agree with the Python probes`);

const jsonl = path.join(__dirname, "responses.jsonl");
if (fs.existsSync(jsonl)) {
  const byId = Object.fromEntries(doc.probes.map((p) => [p.id, p]));
  let m = 0, warn = 0;
  for (const line of fs.readFileSync(jsonl, "utf8").split(/\r?\n/)) {
    if (!line.trim()) continue;
    const o = JSON.parse(line);
    if (o.type !== "response" || !byId[o.probe]) continue;
    const p = byId[o.probe];
    m++;
    const s = lib.score(p.target, o.text, gold[p.species]);
    if (s !== o.status) { warn++; console.log(`WARN ${o.probe} ${o.model}: js ${s} vs py ${o.status} on ${JSON.stringify(o.text.slice(0, 60))}`); }
  }
  console.log(`responses.jsonl: ${m - warn}/${m} verdicts agree with the JS scorer`);
}
process.exit(bad ? 1 : 0);
