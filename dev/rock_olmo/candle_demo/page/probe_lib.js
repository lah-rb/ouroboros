// Prompt builders and scorers shared by the page and the node check (test_probe_lib.js).
// They mirror the Python probes: corpus_xml2.head / group + fim_transform.fim_wrap (PSM) for the spectrum -> name
// prompts in §26's sample syntax (build_probes.record_text), corpus_xml.stripped_record for the record pairs;
// demo_scoring.answer_name / judge and probe_scoring.score("bands") for verdicts.
(function (root) {
  const PRE = "<|fim_prefix|>", SUF = "<|fim_suffix|>", MID = "<|fim_middle|>";
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const digits = (v) => String(v).split("").join(" ");
  const psm = (pre, suf) => PRE + pre + SUF + suf + MID;

  // The sample syntax (corpus_xml2): `bandsRel` is [[position cm-1, intensity 1-100 or null], ...]; the bands are written
  // position-sorted, digit by digit, each with rel="" when the intensities are given (all or none, as a sample shows them).
  const sortedBands = (bandsRel) => [...bandsRel].sort((a, b) => a[0] - b[0]);
  const bandElems = (bandsRel) => sortedBands(bandsRel).map(([b, r]) => `<band${r == null ? "" : ` rel="${r}"`}>${digits(b)}</band>`).join("");
  const observedRaman = (bandsRel) => `<raman resolution_cm1="1">${bandElems(bandsRel)}</raman>`;
  // the LIBS block in §23f's measured form: every element's lines at `temperatureK`, unlabeled, in wavelength order, each
  // with its within-element intensity. `peaks` is [[nm, rel], ...] as the probe file stores it: strings already in
  // corpus_xml.libs_peaks_block's spelling (two decimals; rel whole from 1, one decimal below), so the block is rebuilt
  // byte for byte; the digits are spaced like the bands.
  const libsBlock = (peaks, temperatureK) => `<libs temperature_k="${temperatureK}">` + peaks.map(([nm, rel]) => `<peak rel="${rel}">${digits(nm)}</peak>`).join("") + "</libs>";

  // bands -> name: the lookup (corpus_xml2's x2:lookup row): one phase's group, then <species> to fill
  function bandsToName(bandsRel) {
    return psm(`<sample>\n<phase><raman>${bandElems(bandsRel)}</raman><species>`, "</species></phase>\n</sample>");
  }
  // the chain (probe_xml2.prompt_for): the observed Raman block alone -> the phase the model writes
  function ramanToName(bandsRel) {
    return psm(`<sample>\n${observedRaman(bandsRel)}\n`, "\n</sample>");
  }
  // the chain with both blocks: Raman + the LIBS lines -> the phase (its bands and elements, then the name)
  function bandsLinesToName(bandsRel, peaks, temperatureK) {
    return psm(`<sample>\n${observedRaman(bandsRel)}\n${libsBlock(peaks, temperatureK)}\n`, "\n</sample>");
  }
  // name -> formula (granular pair, plain text)
  function nameToFormula(name) {
    return psm(`<mineral species="${esc(name)}" formula="`, '">\n</mineral>');
  }

  // The answer in a generation (demo_scoring.answer_name): for a name, the first <species> of a written phase, else the
  // first line cut at the record's closing quote or the lookup's closing tag.
  function extract(gen, target) {
    const g = gen.replace(/^\s+/, "");
    if (target === "bands") return g.split("\n")[0].trim();
    if (target === "name") {
      const phases = parsePhases(gen);
      if (phases.length) return phases[0].species;
      return g.split("\n")[0].split(/["<]/)[0].trim();
    }
    const stop = target === "formula" ? '"' : "<";
    return g.split(stop)[0].split("\n")[0].trim();
  }
  const canon = (s) => s.replace(/\s+/g, "").replace(/·/g, ".").toLowerCase().replace(/\.+$/, "");
  const numbers = (text, limit) => (text.match(/\d+(?:\.\d+)?/g) || []).slice(0, limit).map(Number);

  // ── the demo's accounting (demo_scoring.py; test_probe_lib.js checks the two agree on every stored response) ──
  const SUB = { "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "⁺": "+", "⁻": "-" };
  const subs = (t) => t.replace(/[₀-₉⁰¹²³⁴-⁹⁺⁻]/g, (c) => SUB[c] ?? c);
  const ELEMENT_WORDS = {"Li": ["lithium"], "Be": ["beryllium"], "B": ["boron", "borate", "boric"], "C": ["carbon"], "N": ["nitrogen", "nitrate", "nitride"], "F": ["fluor"], "Na": ["sodium"], "Mg": ["magnesi"], "Al": ["alumin"], "Si": ["silic"], "P": ["phosph"], "S": ["sulf", "sulph"], "Cl": ["chlor"], "K": ["potassium"], "Ca": ["calcium"], "Sc": ["scandium"], "Ti": ["titan"], "V": ["vanad"], "Cr": ["chrom"], "Mn": ["mangan"], "Fe": ["iron", "ferr"], "Co": ["cobalt"], "Ni": ["nickel"], "Cu": ["copper", "cupr"], "Zn": ["zinc"], "Ga": ["gallium"], "Ge": ["germanium"], "As": ["arsen"], "Se": ["selen"], "Br": ["brom"], "Rb": ["rubidium"], "Sr": ["strontium"], "Y": ["yttrium"], "Zr": ["zircon"], "Nb": ["niobium"], "Mo": ["molybd"], "Ru": ["ruthenium"], "Rh": ["rhodium"], "Pd": ["palladium"], "Ag": ["silver"], "Cd": ["cadmium"], "In": ["indium"], "Sn": ["\\btin\\b", "stann"], "Sb": ["antimon"], "Te": ["tellur"], "I": ["iod"], "Cs": ["caesium", "cesium"], "Ba": ["barium"], "La": ["lanthanum"], "Ce": ["cerium"], "Pr": ["praseodymium"], "Nd": ["neodymium"], "Sm": ["samarium"], "Eu": ["europium"], "Gd": ["gadolinium"], "Tb": ["terbium"], "Dy": ["dysprosium"], "Ho": ["holmium"], "Er": ["erbium"], "Tm": ["thulium"], "Yb": ["ytterbium"], "Lu": ["lutetium"], "Hf": ["hafnium"], "Ta": ["tantal"], "W": ["tungst"], "Re": ["rhenium"], "Os": ["osmium"], "Ir": ["iridium"], "Pt": ["platin"], "Au": ["gold"], "Hg": ["mercur"], "Tl": ["thallium"], "Pb": ["\\blead\\b"], "Bi": ["bismuth"], "Th": ["thorium"], "U": ["uranium", "uranyl"]};
  const OXYGEN_WORDS = ["oxide", "oxid", "oxygen", "hydroxide", "hydrate", "water", "carbonate", "sulfate", "sulphate", "silicate", "phosphate", "borate", "nitrate", "arsenate", "vanadate", "chromate", "molybdate", "tungstate", "tellurate", "tellurite", "selenate", "selenite", "sulfite", "titanate", "niobate", "tantalate", "uranate", "aluminate", "ferrate", "manganate", "antimonate", "germanate", "iodate"];
  const clean = (f) => subs(f).replace(/([A-Z][a-z]?)\d*[+\-](?![A-Za-z(])/g, "$1").replace(/([A-Z][a-z]?)\d*[+\-]/g, "$1")
    .replace(/\[/g, "(").replace(/\]/g, ")").replace(/\{/g, "(").replace(/\}/g, ")");
  const isEl = (e) => e in ELEMENT_WORDS || e === "H" || e === "O";
  function parseBody(str) {
    const stack = [{}];
    let i = 0;
    while (i < str.length) {
      const c = str[i];
      if (c === "(") { stack.push({}); i++; }
      else if (c === ")") {
        if (stack.length === 1) return null;
        const m = str.slice(i + 1).match(/^\d+(?:\.\d+)?/);
        const n = m ? Number(m[0]) : 1;
        i += 1 + (m ? m[0].length : 0);
        const top = stack.pop();
        for (const [el, k] of Object.entries(top)) stack[stack.length - 1][el] = (stack[stack.length - 1][el] || 0) + k * n;
      } else {
        const m = str.slice(i).match(/^([A-Z][a-z]?)(\d+(?:\.\d+)?)?/);
        if (!m || !isEl(m[1])) return null;
        stack[stack.length - 1][m[1]] = (stack[stack.length - 1][m[1]] || 0) + (m[2] ? Number(m[2]) : 1);
        i += m[0].length;
      }
    }
    return stack.length === 1 ? stack[0] : null;
  }
  // element -> count ("CaSO4·2H2O", "Fe(S2)", "Fe3+2O3"); null for a mixed site "(Fe,Mn)" or a non-formula
  function composition(f) {
    f = clean(f).trim();
    if (!f || f.includes(",") || !/^[0-9]*[A-Z(]/.test(f)) return null;
    const total = {};
    for (let part of f.split(/[·•∙.*]/)) {
      part = part.trim();
      if (!part) continue;
      const m = part.match(/^(\d+(?:\.\d+)?)(.*)$/);
      const [mult, body] = m && m[2] && "ABCDEFGHIJKLMNOPQRSTUVWXYZ(".includes(m[2][0]) ? [Number(m[1]), m[2]] : [1, part];
      const parsed = parseBody(body);
      if (!parsed) return null;
      for (const [el, n] of Object.entries(parsed)) total[el] = (total[el] || 0) + n * mult;
    }
    return Object.keys(total).length ? total : null;
  }
  const same = (a, b) => !!a && !!b && Object.keys(a).length === Object.keys(b).length &&
    Object.keys(a).every((k) => k in b && Math.abs(a[k] - b[k]) < 1e-6);
  function formulaStated(gen, formula) {
    const want = composition(formula);
    for (let tok of subs(gen).match(/[A-Z(\[][A-Za-z0-9()\[\]·•.+\-₀-₉⁰-⁹⁺⁻]*/g) || []) {
      if ((tok.match(/\(/g) || []).length !== (tok.match(/\)/g) || []).length) tok = tok.replace(/[.,;:)]+$/, "").replace(/^\(+/, "");
      if (same(composition(tok), want)) return true;
    }
    return canon(subs(gen)).includes(canon(formula));
  }
  function formulaSpelled(gen, formula) {
    const comp = composition(formula);
    const els = new Set(comp ? Object.keys(comp) : clean(formula).match(/[A-Z][a-z]?/g) || []);
    const g = gen.toLowerCase();
    for (const el of els) {
      if (el === "O" || el === "H") continue;
      const words = ELEMENT_WORDS[el];
      if (!words || !words.some((w) => new RegExp(w).test(g))) return false;
    }
    if (els.has("O") && !OXYGEN_WORDS.some((w) => g.includes(w))) return false;
    return [...els].some((e) => e !== "H");
  }
  function scoreName(a, name) {
    // the whole name first (probe_chains.score): a name with "(" in it, e.g. Monazite-(Ce), must be able to HIT
    const al = a.toLowerCase(), nl = name.toLowerCase();
    if (al.startsWith(nl) && (al.length === nl.length || '\n.,;(" \t'.includes(al[nl.length]))) return "HIT";
    const first = a.split(/[\n.,;("]/)[0].trim().toLowerCase();
    if (first === nl) return "HIT";
    return al.includes(nl) ? "NEAR" : "MISS";
  }

  // ── §26's samples (build_sample_probes.py; demo_scoring.judge_sample is the Python side) ─────────────
  // The chain: the observed blocks -> every phase line and the end of the sample.
  function samplePrompt(head) { return psm(head, "\n</sample>"); }
  // The forced group of phase k: the sample, the gold phase lines before k, then an open <phase>.
  function groupPrompt(head, lines, k) { return psm(head + lines.slice(0, k).map((l) => l + "\n").join("") + "<phase>", "</phase>\n</sample>"); }
  const bandsIn = (text) => [...text.matchAll(/<band[^>]*>([\d ]+)<\/band>/g)].map((m) => Number(m[1].replace(/ /g, "")));
  function parsePhases(gen) {
    const text = gen.split("</sample>")[0];
    return [...text.matchAll(/<phase>([\s\S]*?)<\/phase>/g)].map((m) => {
      const sp = m[1].match(/<species>([\s\S]*?)<\/species>/), el = m[1].match(/<elements>([\s\S]*?)<\/elements>/);
      return { species: sp ? sp[1].trim() : "", bands: bandsIn(m[1]), elements: el ? el[1].trim() : "" };
    });
  }
  function parseGroup(gen) {
    let first = gen.split("</phase>")[0].replace(/^\s+/, "");
    if (first.startsWith("<phase>")) first = first.slice("<phase>".length);
    const sp = first.match(/<species>([\s\S]*?)<\/species>/);
    return { claimed: bandsIn(first.split("<species>")[0]), named: sp ? sp[1].trim() : "" };
  }
  const nameHit = (a, name) => scoreName(a, name) === "HIT";
  // {status, ...detail}: sample>phases needs the whole set (order free) for a HIT, the strongest phase first for a NEAR;
  // sample>group (phase k) needs exactly the phase's bands for a HIT, half right by precision and recall for a NEAR.
  function scoreSample(pair, gen, sample, k) {
    if (pair === "sample>phases") {
      const phases = parsePhases(gen);
      const pred = phases.map((p) => p.species), goldNames = sample.phases.map((p) => p.species);
      const found = goldNames.map((g) => pred.some((a) => nameHit(a, g)));
      const extra = pred.filter((a) => !goldNames.some((g) => nameHit(a, g)));
      const firstOk = pred.length > 0 && nameHit(pred[0], goldNames[0]);
      return { status: found.every(Boolean) && !extra.length ? "HIT" : firstOk ? "NEAR" : "MISS", phases, found, firstOk, nExtra: extra.length };
    }
    const { claimed, named } = parseGroup(gen);
    const goldBands = sample.phases[k].bands, c = [...new Set(claimed)];
    const inter = c.filter((b) => goldBands.includes(b)).length;
    const precision = c.length ? inter / c.length : 0, recall = goldBands.length ? inter / goldBands.length : 0;
    const exact = goldBands.length > 0 && c.length === goldBands.length && inter === goldBands.length;
    const everyBand = sample.observed.length > 0 && sample.observed.every(([b]) => c.includes(b));
    return { status: exact ? "HIT" : precision >= 0.5 && recall >= 0.5 ? "NEAR" : "MISS", claimed, named, precision, recall, everyBand };
  }

  // -> "HIT" | "NEAR" | "MISS". `pair` matters for formula -> name, where naming a polymorph twin is NEAR, and for
  // the sample pairs, where `gold` is the sample and `k` the forced phase.
  function score(target, gen, gold, pair, k) {
    if (typeof pair === "string" && pair.startsWith("sample>")) return scoreSample(pair, gen, gold, k).status;
    const a = extract(gen, target);
    if (target === "name") {
      let st = scoreName(a, gold.name);
      if (st === "HIT" && parsePhases(gen).length > 1) st = "NEAR";  // a chain answer: the species first, then phases that are not there
      if (st === "MISS" && pair === "formula>name" && (gold.polymorphs || []).some((p) => scoreName(a, p) === "HIT")) return "NEAR";
      return st;
    }
    if (target === "formula") {
      const tok = a.trim().split(/[\s,;]/)[0].replace(/\.+$/, "");
      const f = canon(gold.formula);
      if (canon(tok) === f || canon(a.replace(/\.+$/, "")) === f) return "HIT";
      if (canon(a).includes(f)) return "NEAR";
      return formulaStated(gen, gold.formula) || formulaSpelled(gen, gold.formula) ? "NEAR" : "MISS";
    }
    // bands: every reference band within ±10 cm-1 of one of the first 12 numbers, one-to-one; some is NEAR
    const free = numbers(gen, 12);
    let hit = 0;
    for (const b of gold.bands) {
      const k = free.findIndex((x) => Math.abs(x - b) <= 10);
      if (k >= 0) { hit++; free.splice(k, 1); }
    }
    return hit === gold.bands.length ? "HIT" : hit ? "NEAR" : "MISS";
  }

  // The band positions a fill wrote, for display: <top>1086</top><next>282</next> -> [1086, 282]
  function bandList(gen) {
    return [...extract(gen, "bands").matchAll(/<(?:top|next)>\s*([\d.]+)\s*</g)].map((m) => Number(m[1]));
  }

  const api = { bandsToName, ramanToName, bandsLinesToName, nameToFormula, extract, score, bandList, digits, composition, formulaStated, formulaSpelled,
    samplePrompt, groupPrompt, parsePhases, parseGroup, scoreSample, nameHit, bandElems };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ProbeLib = api;
})(this);
