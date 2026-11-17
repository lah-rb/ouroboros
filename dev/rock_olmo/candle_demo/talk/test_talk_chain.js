// node test_talk_chain.js: the page's chain rebuilds every prompt of the rehearsal run byte for byte from the run's own
// outputs, and its parsers read those outputs as the Python chain did.
const C = require("./chain.js");
const d = require("./talk_data.json");
let ok = 0, bad = 0;
const check = (cond, what) => { if (cond) ok++; else { bad++; console.log("FAIL", what); } };
for (const s of d.samples) {
  const r = s.rehearsal, st = {};
  for (const key of C.STEPS) {
    const want = r[key];
    check(!!want, `${s.id} ${key}: in the rehearsal`);
    if (!want) continue;
    const got = C.fim(C.step(key, s, st).text);
    check(got === want.prompt, `${s.id} ${key}: prompt\n--- got\n${JSON.stringify(got)}\n--- want\n${JSON.stringify(want.prompt)}`);
    C.apply(key, s, st, want.output);
  }
  check(C.same(st.name1, s.gold[0]) || C.same(st.name1, s.gold[1]), `${s.id}: first name a phase of the sample (${st.name1})`);
  check(st.stop === true, `${s.id}: the stop at the end`);
  console.log(s.id, JSON.stringify(st));
}
check(C.parseElements("Fe O Si</elements>") === "Fe O Si" && C.parseElements(" O Si Fe\n") === "Fe O Si", "parseElements");
check(C.parseSlot("<|extra_id_0|>") === C.STOP && C.parseSlot("Quartz</species>") === "Quartz", "parseSlot");
const pw = C.parseWritten("<band>2 0 5</band><band>4 6 5</band><band>9 9 9</band>", [205, 226, 465]);
check(pw.claimed.join() === "205,465" && pw.stray.join() === "999", "parseWritten");
console.log(`${ok} passed, ${bad} failed`);
process.exit(bad ? 1 : 0);
