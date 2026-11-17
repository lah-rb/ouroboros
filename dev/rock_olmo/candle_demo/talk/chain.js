// The fresh assign chain in the browser (probe_xml7.drive_assign with the readouts' settings: xml8 prompts, the
// written-bands assign form, the minor floor 2), the prompt builders and parsers byte for byte the Python ones
// (corpus_xml4 / 6 / 8, probe_xml7, probe_steps); test_talk_chain.js checks them against the rehearsal trace.
// One sample's steps:
//   read     the LIBS block -> the elements                    readPrompt
//   name1    elements + the whole Raman block -> phase 1        slotPrompt(all bands, [], read)
//   assign1  + phase 1 named -> its bands, written out          assignPrompt(all bands, [name1], 0, read)
//   recall1  phase 1's name -> its elements (the fact row)      factPrompt(name1); code subtracts bands and elements
//   name2    the remainder + the elements left -> a name        slotPrompt(remainder, [], left)   (asked fresh, slot 1)
//   assign2  + phases 1, 2 named -> phase 2's bands             assignPrompt(remainder, [name1, name2], 1, left)
//   confirm  the whole block, both names, phase 3 blank         slotPrompt(all bands, [name1, name2], read): the stop due
(function (root) {
  const MARK = "\u0000", STOP = "<|extra_id_0|>";
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const fim = (text) => {
    const i = text.indexOf(MARK);
    return "<|fim_prefix|>" + text.slice(0, i) + "<|fim_suffix|>" + text.slice(i + 1) + "<|fim_middle|>";
  };
  const doc = (...parts) => ["<sample>", ...parts.filter((p) => p), "</sample>"].join("\n");
  const elementsLine = (el) => (el ? `<elements>${el}</elements>` : "");
  // bands: [{b, el}] -- the element strings as the corpus renders them (rel as the sample shows it, never renormalised)
  const block = (grid, bands) => `<raman resolution_cm1="${grid}">` + [...bands].sort((x, y) => x.b - y.b).map((x) => x.el).join("") + "</raman>";
  const phasesText = (names, blank) => names.map((n, i) => `<phase id="${i + 1}"><species>${i === blank ? MARK : esc(n)}</species></phase>`).join("");

  const readText = (libs) => "<sample>\n" + libs + "\n<elements>" + MARK + "</elements>\n</sample>";
  const slotText = (grid, bands, namesBefore, elements) => doc(elementsLine(elements), block(grid, bands), phasesText([...namesBefore, "?"], namesBefore.length));
  const assignText = (grid, bands, names, k, elements) =>
    doc(elementsLine(elements), block(grid, bands), phasesText(names.slice(0, k + 1)), `<assign id="${k + 1}" content="bands">${MARK}</assign>`);
  const factText = (name) => `<sample>\n<phase><species>${esc(name)}</species><elements>${MARK}</elements></phase>\n</sample>`;

  // parsers (probe_steps.parse_elements / parse_name, probe_xml7.parse_slot / parse_written)
  const clean = (g) => String(g || "").split("<|endoftext|>").join("").split("<|pad|>").join("");
  const firstLine = (g) => clean(g).replace(/^\s+/, "").split(/[<\n]/)[0];
  function parseElements(g) {
    const syms = firstLine(g).match(/\b[A-Z][a-z]?\b/g) || [];
    return [...new Set(syms)].sort().join(" ");
  }
  function parseSlot(g) {
    const t = clean(g).replace(/^\s+/, "");
    if (t.startsWith(STOP)) return STOP;
    return t.split(/[<\n]/)[0].trim();
  }
  function parseWritten(g, positions) {
    const head = clean(g).split("</assign>")[0];
    const written = [...head.matchAll(/<band[^>]*>([\d ]+)<\/band>/g)].map((m) => parseInt(m[1].replace(/ /g, ""), 10));
    if (!written.length) return null;
    const set = new Set(written);
    return { claimed: positions.filter((b) => set.has(b)), stray: written.filter((b) => !positions.includes(b)), n: written.length };
  }
  const minus = (a, b) => {
    const drop = new Set((b || "").split(" ").filter(Boolean));
    return (a || "").split(" ").filter((x) => x && !drop.has(x)).sort().join(" ") || null;
  };
  const same = (a, b) => !!a && !!b && a.trim().toLowerCase() === b.trim().toLowerCase();

  // One sample's step: its prompt document (with the MARK), the generation settings, and how its output updates `st`.
  // `st` holds the sample's chain so far: {read, name1, claimed1, recall1, name2, claimed2, stop}.
  function step(key, sample, st) {
    const all = sample.bands, grid = sample.grid, A = all.map((x) => x.b);
    const rest1 = () => all.filter((x) => !(st.claimed1 || []).includes(x.b));
    const left = () => minus(st.read, st.recall1);
    switch (key) {
      case "read":
        return { text: readText(sample.libs), kind: "read" };
      case "name1":
        return { text: slotText(grid, all, [], st.read || null), kind: "slot" };
      case "assign1":
        return { text: assignText(grid, all, [st.name1], 0, st.read || null), kind: "assign", positions: A };
      case "recall1":
        return { text: factText(st.name1), kind: "elements" };
      case "name2":
        return { text: slotText(grid, rest1(), [], left()), kind: "slot", bands: rest1() };
      case "assign2":
        return { text: assignText(grid, rest1(), [st.name1, st.name2], 1, left()), kind: "assign", positions: rest1().map((x) => x.b) };
      case "confirm":  // the names the chain holds (a floor or a stop before the second name leaves one)
        return { text: slotText(grid, all, [st.name1, st.name2].filter((n) => n && n !== STOP), st.read || null), kind: "slot" };
    }
    throw new Error("unknown step " + key);
  }
  // Why a step cannot run on this state (the chain ended before it), or null. The Python chain's rules: no name, or the
  // stop, ends the chain; fewer than ASSIGN_MIN bands left skips the second name (the floor) and goes to the confirm.
  const ASSIGN_MIN = 2;
  const named = (n) => !!n && n !== STOP;
  function blocked(key, sample, st) {
    const left = sample.bands.length - (st.claimed1 || []).length;
    if (key === "read" || key === "name1") return null;
    if (!named(st.name1)) return st.name1 === STOP ? "the model stopped before naming anything" : "no first name to build on";
    if (key === "assign1" || key === "recall1" || key === "confirm") return null;
    if (left < ASSIGN_MIN) return `${left} band${left === 1 ? "" : "s"} left: under the floor of ${ASSIGN_MIN}, the chain goes to the confirm`;
    if (key === "name2") return null;
    if (!named(st.name2)) return st.name2 === STOP ? "the model stopped after one name" : "no second name to build on";
    return null;
  }
  // Apply a generation to the state.
  function apply(key, sample, st, out) {
    const s = step(key, sample, st);
    if (key === "read") st.read = parseElements(out) || null;
    else if (key === "name1") st.name1 = parseSlot(out) || null;
    else if (key === "recall1") st.recall1 = parseElements(out) || null;
    else if (key === "name2") st.name2 = parseSlot(out) || null;
    else if (key === "assign1" || key === "assign2") {
      const p = parseWritten(out, s.positions);
      st[key === "assign1" ? "claimed1" : "claimed2"] = p ? p.claimed : [];
    } else if (key === "confirm") st.stop = parseSlot(out) === STOP;
    return st;
  }
  // Truth for the page's check marks (the sample's own band owners; a shared band goes with its first owner).
  function truth(sample, name) {
    return sample.bands.filter((x) => x.owners.some((o) => same(o, name))).map((x) => x.b);
  }
  const STEPS = ["read", "name1", "assign1", "recall1", "name2", "assign2", "confirm"];
  const api = { MARK, STOP, STEPS, ASSIGN_MIN, esc, fim, doc, block, phasesText, readText, slotText, assignText, factText, parseElements, parseSlot, parseWritten, minus, same, named, step, blocked, apply, truth };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.RockChain = api;
})(typeof window !== "undefined" ? window : globalThis);
