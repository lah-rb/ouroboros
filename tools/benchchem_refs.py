#!/usr/bin/env python3
"""Discovery leads from the references in BenchChem's mineral documentation hubs.

WHY (operator, 2026-10-08). BenchChem's product "Documentation Hubs" are
machine-written guides -- never corpus text (second-hand numbers with errors,
"all rights reserved", sales boilerplate; the topaz hub even mixes in the
cryo-EM picker and the image-upscaler called Topaz) -- but every guide cites
its sources by URL. Resolved to works and checked against the databank, those
citations are LEADS: the topaz hub alone gave 22 papers new to the databank,
~8 of them on-topic and open access.

  crawl    breadth-first from seed products over each hub's related-product
           links, following only products named after a mineral (the IMA
           list + groups, varieties and pigments) plus one hop through a
           mineral-class product ("silicate"); 10 s between requests
           (robots.txt Crawl-delay), Retry-After honoured on 429. Each hub
           is saved gzipped; crawl.jsonl logs every fetch. Since 2026-12 the
           site answers every plain HTTP client with a "Verifying browser"
           page: the crawl stops there and books nothing (BROWSER_CHECK). The
           hubs were largely explored by then; the next attempt should open
           them in a full browser environment.
  resolve  every hub's outside links -> works: a DOI in the URL, publisher
           patterns (MDPI, RSC, arXiv), title slugs (ResearchGate, Semantic
           Scholar, GeoScienceWorld, SciSpace) against the local OpenAlex
           identity index, PubMed/PMC ids via NCBI's ID converter; then
           known/new against the databank and OA status + field from the
           local works_meta. Writes leads.jsonl (one row per hub x work).
  report   the yield per hub and in all: new works, new open access, new
           open access in the corpus's fields.
  abstracts       title/venue/abstract for the new works in the corpus's
                  fields (open and closed) from the OpenAlex API, 50 per call.
  labels-prep     ~60-work batches for a Sonnet relevance pass (the manual
                  intake's brief: core / relevant / peripheral / off-topic).
  labels-merge    clean label files only (repeated-reason rule) ->
                  labelled.jsonl and the yield by label x open/closed.
  book            core/relevant works -> databank records (open: oa_unresolved
                  + oa_new_leads for the recovery lane's tier 0; closed:
                  closed) + their labels in manual_intake/priority_labels.

Only `book --apply` writes to the databank.

    python tools/benchchem_refs.py crawl --seed b1169984 --max-hubs 50
    python tools/benchchem_refs.py resolve
    python tools/benchchem_refs.py report
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import gzip
import html as htmllib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # agent.* (the booking)
from tools.corpus import (  # noqa: E402
    DEFAULT_CORPUS,
    OPENALEX_IDENTITY_DB,
    OPENALEX_META_DB,
)
from agent.credentials import contact_email, user_agent  # noqa: E402
from agent.databank import DATABANK_PATH, jsonl_rows  # noqa: E402
from agent.duplicates import normalized_doi  # noqa: E402

OUT = Path(os.path.expanduser("~/corpora/benchchem_hubs"))
WS = DEFAULT_CORPUS
IMA = Path(os.path.expanduser("~/corpora/mineral-refs/mindat/minerals_ima.jsonl"))
IDENTITY_DB = OPENALEX_IDENTITY_DB
META_DB = OPENALEX_META_DB
HUB_URL = "https://www.benchchem.com/product/{pid}/docs"
DELAY_S = 10.0  # robots.txt Crawl-delay for AI crawlers (2026-09-24); --delay raises it
#: A BLOCK IS NOT A RESULT (2026-10-10). The 2026-10-10 full run was blocked
#: mid-walk and the block answered 404 as well as 403: the walk booked letters
#: m..9 as FINISHED (m/1120 "404" holds 100 items) and 102 hubs as fetched.
#: Only a 200 is an answer: an index letter ends on a 200 page with no items
#: (how a..l ended), a hub is done on a 200; anything else stops the run
#: unbooked, and a re-run resumes from there.
BLOCK_STOP = 3  # consecutive non-200 hub fetches that end a crawl run
#: fetch()'s status for the site's browser-check interstitial: HTTP 200 with a
#: "Verifying browser" page and no hub in it. This crawler sends no cookie and
#: runs no script to pass it, so the crawl stops there.
BROWSER_CHECK = 0
_BROWSER_CHECK_TITLE = re.compile(r"<title>\s*Verifying browser\s*</title>", re.I)
BROWSER_CHECK_NOTE = (
    "benchchem.com answers with its browser check, which this crawler does not "
    "pass. The next attempt should open the hubs in a full browser environment."
)

# Names the catalogue uses that are not IMA species: groups, varieties,
# rocks-as-products and the historical pigments the corpus collects.
EXTRA_NAMES = """
garnet feldspar plagioclase mica tourmaline serpentine amphibole pyroxene olivine
chlorite smectite illite zeolite clay kaolin bentonite apatite scapolite jade
nephrite jadeite agate chalcedony jasper onyx opal amethyst citrine kunzite hiddenite
ruby sapphire emerald aquamarine morganite heliodor alexandrite peridot tanzanite
moonstone labradorite obsidian pumice lapis lazuli ultramarine ochre umber sienna
vermilion smalt verdigris egyptian blue prussian blue lead white chrome yellow
asbestos vermiculite diatomite tripoli emery bauxite laterite limonite
biotite glauconite lepidolite zinnwaldite hydroxyapatite wolframite attapulgite
palygorskite amosite crocidolite chrysotile ilmenite leucoxene
""".split()
EXTRA_NAMES += [
    "lapis lazuli",
    "egyptian blue",
    "prussian blue",
    "lead white",
    "chrome yellow",
    "fuller's earth",
    "diatomaceous earth",
]
# IMA species whose names are everyday reagents: the catalogue's "Acetamide,
# N-[...]" and "Urea" products are chemistry, not mineralogy
NOT_MINERALS = {"acetamide", "urea", "allantoin", "guanine"}
# words a catalogue appends to a mineral's name ("Talc powder", "Kaolin, washed")
FORM_WORDS = set(
    """powder powders nanopowder crystal crystals mineral natural ore sand flour granules
    granular pieces piece lump lumps chips fine micronized pure grade technical reagent
    nanoparticles nanoparticle particles dust nanoclay clay stone rock specimen synthetic
    calcined activated washed acid-washed light heavy precipitated purified mesh nm um µm
    micron microns""".split()
)
# a mineral CLASS product may link on to minerals: one hop through it
BRIDGE = re.compile(
    r"^(alumino)?(silicate|silica|carbonate|oxide|sulfide|sulphide|sulfate|phosphate|"
    r"borate|halide|clay|zeolite|mineral|gemstone)s?$",
    re.I,
)
# OpenAlex fields that hold >= 2 % of the accepted corpus (measured 2026-10-08
# on 828 accepted DOIs): the on-topic proxy in the report, not a verdict.
CORPUS_FIELDS = {
    "Engineering", "Arts and Humanities", "Materials Science", "Physics and Astronomy",
    "Earth and Planetary Sciences", "Chemistry", "Environmental Science", "Energy",
    "Chemical Engineering",
}  # fmt: skip
# MDPI journal ISSN -> DOI prefix (10.3390/<abbrev><vol><issue:02><art:04>)
MDPI = {
    "2075-163X": "min", "2073-4352": "cryst", "1996-1944": "ma", "1420-3049": "molecules",
    "1424-8220": "s", "2076-3417": "app", "2076-3263": "geosciences", "2571-9408": "heritage",
    "2079-4991": "nano", "2079-6412": "coatings", "2072-4292": "rs", "1422-0067": "ijms",
    "2227-9040": "chemosensors", "2304-6740": "inorganics", "2073-4360": "polym",
    "2075-4701": "met", "2504-477X": "jcs", "2412-3811": "infrastructures", "2571-6131": "ceramics",
    "2073-4344": "catal", "2077-0375": "membranes", "2079-6374": "bios", "2304-8158": "foods",
    "2410-3896": "quantumbeam", "2624-8549": "chemistry", "2076-3921": "antiox",
    "2072-666X": "mi", "2071-1050": "su", "1996-1073": "en", "2073-4441": "w",
}  # fmt: skip
_DOI = re.compile(r"(10\.\d{4,9}/[^\s?#\"<>&]+)")
_SKIP_HOSTS = (
    "fonts.googleapis",
    "fonts.gstatic",
    "googletagmanager",
    "google-analytics",
)


def norm_title(t: str) -> str:
    """The identity index's title_norm: lowercase, non-alphanumerics -> one space."""
    return re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()


def mineral_names(path: Path = IMA) -> set[str]:
    names = set(EXTRA_NAMES)
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                n = json.loads(line).get("name")
            except json.JSONDecodeError:
                continue
            if n:
                names.add(n.lower())
    return names


def product_name(anchor: str) -> str:
    """'Topaz (B1169500)' -> 'topaz'."""
    t = re.sub(r"\(B\d+\)", " ", htmllib.unescape(re.sub(r"<[^>]+>", " ", anchor)))
    return re.sub(r"\s+", " ", t).strip().lower()


def is_mineral(name: str, names: set[str]) -> bool:
    """A product named after a mineral: the name itself (a trailing
    parenthetical dropped), its part before a comma, or a mineral name
    followed only by form words / sizes ("Talc powder", "Kaolin, washed").
    "Lead(II) acetate" and "Copper sulfate" are reagents, not minerals."""
    n = re.sub(r"\s+\(.*?\)", " ", " " + name.lower()).strip()
    n = re.sub(r"\s+", " ", n)
    if n in NOT_MINERALS:
        return False
    if n in names:
        return True
    words = [w for w in re.split(r"[\s,;/]+", n) if w]
    for k in (2, 1):
        head, rest = " ".join(words[:k]), words[k:]
        if (
            len(words) > k
            and head in names
            and all(
                w in FORM_WORDS or re.fullmatch(r"[\d.<>%~-]+(nm|um|µm|mesh|%)?", w)
                for w in rest
            )
        ):
            return True
    return False


def parse_hub(page: str) -> dict:
    """Name, related products and outside links of one hub page."""
    m = re.search(r"<title>(.*?)</title>", page, re.S)
    title = htmllib.unescape(m.group(1)).strip() if m else ""
    name = re.sub(r"\s*Documentation Hub.*$", "", title).strip()
    related: dict[str, str] = {}
    for pid, anchor in re.findall(
        r'<a[^>]+href="(?:https://www\.benchchem\.com)?/product/(b\d+)(?:/docs)?[^"]*"[^>]*>(.*?)</a>',
        page,
        re.S,
    ):
        nm = product_name(anchor)
        if nm and pid not in related:
            related[pid] = nm
    links = []
    for u in re.findall(r'href="(https?://[^"]+)"', page):
        u = htmllib.unescape(u)
        host = urllib.parse.urlparse(u).netloc.lower()
        if "benchchem.com" in host or any(s in host for s in _SKIP_HOSTS):
            continue
        if u not in links:
            links.append(u)
    return {"title": title, "name": name, "related": related, "links": links}


def classify(url: str) -> tuple[str, str]:
    """(kind, value): ('doi', doi) | ('title', normalised title) |
    ('prefix', normalised title prefix) | ('pmid'|'pmcid', id) | ('web', '')."""
    u = urllib.parse.unquote(url)
    p = urllib.parse.urlparse(u)
    host, path = p.netloc.lower(), p.path
    if "arxiv.org" in host:
        m = re.search(r"/(?:abs|pdf)/([\w.\-/]+?)(?:v\d+)?(?:\.pdf)?$", path)
        if m:
            return "doi", f"10.48550/arxiv.{m.group(1).lower()}"
    m = _DOI.search(u)
    if m:
        d = m.group(1).rstrip(".,;)/").lower()
        for suf in (".pdf", "/full", "/abstract", "/pdf", "/html", "/epdf", "/meta"):
            if d.endswith(suf):
                d = d[: -len(suf)]
        return "doi", d
    parts = [x for x in path.split("/") if x]
    if "mdpi.com" in host and len(parts) >= 4 and parts[0].upper() in MDPI:
        vol, issue, art = parts[1], parts[2], parts[3]
        if vol.isdigit() and issue.isdigit() and art.isdigit():
            return (
                "doi",
                f"10.3390/{MDPI[parts[0].upper()]}{int(vol)}{int(issue):02d}{int(art):04d}",
            )
    if "pubs.rsc.org" in host:
        m = re.search(r"/([a-z]\d[a-z]{2}\d{5}[a-z])", path, re.I)
        if m:
            return "doi", "10.1039/" + m.group(1).lower()
    if "ncbi.nlm.nih.gov" in host:
        m = re.search(r"PMC(\d+)", u)
        if m:
            return "pmcid", "PMC" + m.group(1)
        m = re.search(r"pubmed(?:\.ncbi\.nlm\.nih\.gov)?/(\d+)", u)
        if m:
            return "pmid", m.group(1)
    if "researchgate.net" in host and "/publication/" in path:
        slug = path.split("/publication/")[1].split("/")[0]
        return "title", norm_title(re.sub(r"^\d+_", "", slug).replace("_", " "))
    if "semanticscholar.org" in host and "/paper/" in path and len(parts) >= 3:
        return "title", norm_title(parts[1].replace("-", " "))
    if "geoscienceworld.org" in host and parts and not parts[-1].isdigit():
        return "prefix", norm_title(parts[-1].replace("-", " "))
    if "scispace.com" in host and parts:
        slug = re.sub(r"\.pdf$", "", parts[-1])
        return "prefix", norm_title(
            re.sub(r"-[0-9a-z]{6,10}$", "", slug).replace("-", " ")
        )
    return "web", ""


# ── crawl ─────────────────────────────────────────────────────────────


def fetch(url: str, tries: int = 3) -> tuple[int, str]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": user_agent(), "Accept": "text/html"},
    )
    for _ in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                page = r.read().decode("utf-8", errors="replace")
                if _BROWSER_CHECK_TITLE.search(page):
                    return BROWSER_CHECK, ""
                return r.status, page
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = float(e.headers.get("Retry-After") or 60)
                print(f"  429: waiting {wait:.0f} s", flush=True)
                time.sleep(min(wait, 600))
                continue
            return e.code, ""
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"  fetch error {e}; retrying in 30 s", flush=True)
            time.sleep(30)
    return 0, ""


def cmd_crawl(a) -> int:
    out = Path(a.out)
    (out / "hubs").mkdir(parents=True, exist_ok=True)
    log = out / "crawl.jsonl"
    done: dict[str, dict] = {}
    if log.exists():
        for line in open(log, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == 200:  # a blocked fetch is not done
                done[r["pid"]] = r
    names = mineral_names()
    queue: list[tuple[str, str, bool]] = [(s.lower(), "", False) for s in a.seed]
    if a.from_index:
        queue += [(pid, nm, False) for pid, nm in sorted(index_seeds(out).items())]
    for r in done.values():  # resume: re-queue the frontier of finished hubs
        for pid, nm in (r.get("related") or {}).items():
            if is_mineral(nm, names) or (BRIDGE.match(nm) and not r.get("bridge")):
                queue.append((pid, nm, not is_mineral(nm, names)))
    hubs = sum(1 for r in done.values() if r.get("mineral") and r.get("links"))
    fetched, last, blocked = 0, 0.0, 0
    retried: set[str] = set()
    while queue and hubs < a.max_hubs and fetched < a.max_fetches:
        pid, nm, bridge = queue.pop(0)
        if pid in done:
            continue
        wait = DELAY_S - (time.time() - last)
        if wait > 0:
            time.sleep(wait)
        last = time.time()
        status, page = fetch(HUB_URL.format(pid=pid))
        fetched += 1
        if status == BROWSER_CHECK:
            print(f"BLOCKED at {pid}: {BROWSER_CHECK_NOTE}", flush=True)
            return 2
        if status != 200:
            blocked += 1
            print(
                f"{fetched:4d} {pid:10s} {status} (not booked; {blocked} in a row)",
                flush=True,
            )
            if blocked >= BLOCK_STOP:
                print(
                    f"BLOCKED: {blocked} non-200 answers in a row; stopping (re-run resumes)",
                    flush=True,
                )
                return 2
            if pid not in retried:  # one retry per run; a re-run tries again
                retried.add(pid)
                queue.append((pid, nm, bridge))
            continue
        blocked = 0
        hub = (
            parse_hub(page)
            if status == 200
            else {"name": nm, "related": {}, "links": []}
        )
        mineral = is_mineral(hub["name"] or nm, names)
        row = {
            "pid": pid, "name": hub["name"] or nm, "status": status, "bytes": len(page),
            "mineral": mineral, "bridge": bridge, "links": len(hub["links"]),
            "related": hub["related"], "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }  # fmt: skip
        if status == 200 and page:
            with gzip.open(
                out / "hubs" / f"{pid}.html.gz", "wt", encoding="utf-8"
            ) as fh:
                fh.write(page)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        done[pid] = row
        if mineral and hub["links"]:
            hubs += 1
        print(f"{fetched:4d} {pid:10s} {status} {row['name'][:40]:40s} links {row['links']:4d} "
              f"related {len(hub['related'])} | mineral hubs {hubs}", flush=True)  # fmt: skip
        for rp, rn in hub["related"].items():
            if rp in done:
                continue
            if is_mineral(rn, names):
                queue.append((rp, rn, False))
            elif BRIDGE.match(rn) and not bridge:
                queue.append((rp, rn, True))
    print(
        f"stopped: {hubs} mineral hubs, {fetched} fetches this run, queue {len(queue)}"
    )
    return 0


# ── the product-name index (operator, 2026-10-09) ────────────────────
#
# The related-product graph from topaz reaches only 57 mineral hubs (the
# frontier emptied: most hubs relate one product, the rest are reagents).
# /sitemappage/product_name/<letter>/<page> lists every product by name, 100
# per page and unsorted within a letter, so the whole index is walked once
# (resumable; ~300 pages for "a") and the mineral-named products become the
# crawl's seeds.

INDEX_URL = "https://www.benchchem.com/sitemappage/product_name/{letter}/{page}"
INDEX_LETTERS = "abcdefghijklmnopqrstuvwxyz0123456789"


def parse_index(page: str) -> list[tuple[str, str]]:
    out = []
    for pid, anchor in re.findall(
        r'<a[^>]+href="(?:https://www\.benchchem\.com)?/product/(b\d+)"[^>]*>(.*?)</a>',
        page,
        re.S,
    ):
        nm = re.sub(
            r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", " ", anchor))
        ).strip()
        if nm:
            out.append((pid, nm))
    return out


def cmd_index(a) -> int:
    out = Path(a.out)
    path = out / "index.jsonl"
    done: dict[str, int] = {}  # letter -> last page fetched (-1: finished)
    if path.exists():
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("end") and r.get("status") == 200:
                done[r["letter"]] = -1
            elif r.get("end"):
                continue  # a blocked answer booked as an end (pre-2026-10-10)
            elif done.get(r["letter"]) != -1:
                done[r["letter"]] = max(done.get(r["letter"], 0), r["page"])
    names = mineral_names()
    last = 0.0
    for letter in a.letters or INDEX_LETTERS:
        if done.get(letter) == -1:
            continue
        page = done.get(letter, 0) + 1
        while True:
            wait = DELAY_S - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.time()
            status, html = fetch(INDEX_URL.format(letter=letter, page=page))
            if status != 200:
                why = (
                    BROWSER_CHECK_NOTE if status == BROWSER_CHECK else f"HTTP {status}"
                )
                print(
                    f"BLOCKED at {letter}/{page}: {why}; stopping (re-run resumes)",
                    flush=True,
                )
                return 2
            items = parse_index(html)
            with open(path, "a", encoding="utf-8") as fh:
                if not items:
                    fh.write(
                        json.dumps(
                            {
                                "letter": letter,
                                "page": page,
                                "end": True,
                                "status": status,
                            }
                        )
                        + "\n"
                    )
                    break
                fh.write(json.dumps({"letter": letter, "page": page, "items": items,
                                     "minerals": [p for p, n in items if is_mineral(n, names)]}) + "\n")  # fmt: skip
            if page % 25 == 0:
                print(f"{letter}/{page}", flush=True)
            page += 1
        print(f"letter {letter}: {page - 1} pages", flush=True)
    return 0


def index_seeds(out: Path) -> dict[str, str]:
    """Mineral-named products in the walked index (re-matched with today's
    name list, so a widened list needs no re-walk)."""
    names = mineral_names()
    seeds: dict[str, str] = {}
    path = out / "index.jsonl"
    if path.exists():
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            for pid, nm in r.get("items") or []:
                if is_mineral(nm, names):
                    seeds[pid] = nm
    return seeds


# ── resolve ───────────────────────────────────────────────────────────


NCBI_IDCONV = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"


def _effects(out: Path):
    """The agent's effects for this tool's API calls (its HTTP client sends
    the one User-Agent)."""
    from agent.effects.local import LocalEffects

    return LocalEffects(str(out))


async def api_get(fx, url: str, params: dict, timeout: float = 90.0):
    """One GET of a scholarly API through the agent's pacer (per-host spacing,
    Retry-After honoured on a 429). A tool run has no request budget."""
    from agent.actions.scholarly_actions import NO_REQUEST_BUDGET, polite_request

    return await polite_request(
        fx, "GET", url, params=params, timeout=timeout, budget=NO_REQUEST_BUDGET
    )


async def openalex_works(fx, dois: list[str], select: str) -> tuple[list, str]:
    """(works, "") for up to 50 DOIs from the OpenAlex API (one call, one
    credit), or ([], why) when the call failed."""
    from agent.actions.scholarly_actions import _OPENALEX_BASE

    r = await api_get(
        fx,
        f"{_OPENALEX_BASE}/works",
        {"filter": "doi:" + "|".join(dois), "per-page": 50, "select": select,
         "mailto": contact_email()},
    )  # fmt: skip
    if r.status != 200 or not isinstance(r.json_data, dict):
        return [], r.error or f"http {r.status}"
    return list(r.json_data.get("results") or []), ""


async def ncbi_dois(fx, ids: list[str]) -> dict[str, str]:
    """PMID/PMCID -> DOI via NCBI's ID converter (batches of 200).
    The converter takes ONE id type per request (2026-10: a mixed batch is a
    400), so PMC ids and PubMed ids go separately."""
    out: dict[str, str] = {}
    pmc = [i for i in ids if i.upper().startswith("PMC")]
    pm = [i for i in ids if not i.upper().startswith("PMC")]
    batches = [pmc[i : i + 200] for i in range(0, len(pmc), 200)]
    batches += [pm[i : i + 200] for i in range(0, len(pm), 200)]
    for batch in batches:
        r = await api_get(
            fx,
            NCBI_IDCONV,
            {"ids": ",".join(batch), "format": "json", "tool": "ouroboros"},
            timeout=60.0,
        )
        if r.status != 200 or not isinstance(r.json_data, dict):
            print(f"  NCBI idconv failed: {r.error or f'http {r.status}'}")
            continue
        for rec in r.json_data.get("records") or []:
            if rec.get("doi"):
                for k in ("pmid", "pmcid"):
                    if rec.get(k):
                        out[str(rec[k])] = rec["doi"]
    return out


def databank_index(ws: Path = WS) -> tuple[set[str], set[str]]:
    """(DOIs, normalised titles) of the databank's current rows."""
    dois, titles = set(), set()
    for r in jsonl_rows(ws / DATABANK_PATH, required=True).values():
        d = normalized_doi(r.get("doi"))
        if d:
            dois.add(d)
        if r.get("title"):
            titles.add(norm_title(r["title"]))
    return dois, titles


def cmd_resolve(a) -> int:
    import duckdb

    out = Path(a.out)
    hubs = {}
    for line in open(out / "crawl.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r.get("mineral") and r.get("links"):
            hubs[r["pid"]] = r
    pairs = []  # (pid, url, kind, value)
    for pid, r in hubs.items():
        with gzip.open(out / "hubs" / f"{pid}.html.gz", "rt", encoding="utf-8") as fh:
            hub = parse_hub(fh.read())
        for u in hub["links"]:
            kind, val = classify(u)
            pairs.append((pid, u, kind, val))
    ids = sorted({v for _, _, k, v in pairs if k in ("pmid", "pmcid")})
    ncbi = asyncio.run(ncbi_dois(_effects(out), ids)) if ids else {}
    idn = duckdb.connect(str(IDENTITY_DB), read_only=True)
    titles = sorted({v for _, _, k, v in pairs if k == "title" and len(v) >= 20})
    prefixes = sorted({v for _, _, k, v in pairs if k == "prefix" and len(v) >= 25})
    by_title: dict[str, tuple] = {}
    if titles:
        idn.execute("CREATE TEMP TABLE qt (t VARCHAR)")
        idn.executemany("INSERT INTO qt VALUES (?)", [[t] for t in titles])
        for t, wid, doi, title in idn.execute(
            "SELECT qt.t, w.id, w.doi, w.title FROM qt JOIN works_identity w ON w.title_norm = qt.t"
        ).fetchall():
            if t not in by_title or (doi and not by_title[t][1]):
                by_title[t] = (wid, doi, title)
    if prefixes:
        idn.execute("CREATE TEMP TABLE qp (p VARCHAR, k VARCHAR)")
        idn.executemany("INSERT INTO qp VALUES (?, ?)", [[p, p[:25]] for p in prefixes])
        hits = collections.defaultdict(list)
        for p, wid, doi, title in idn.execute(
            "SELECT qp.p, w.id, w.doi, w.title FROM qp JOIN works_identity w "
            "ON left(w.title_norm, 25) = qp.k WHERE starts_with(w.title_norm, qp.p)"
        ).fetchall():
            hits[p].append((wid, doi, title))
        for p, hs in hits.items():
            with_doi = [h for h in hs if h[1]]
            if len({h[1] for h in with_doi}) == 1 or (len(hs) == 1):
                by_title[p] = (with_doi or hs)[0]
    known_dois, known_titles = databank_index()
    rows = []
    for pid, u, kind, val in pairs:
        doi, title = "", ""
        if kind == "doi":
            doi = val
        elif kind in ("pmid", "pmcid"):
            doi = ncbi.get(val, "")
        elif kind in ("title", "prefix") and val in by_title:
            _, doi, title = by_title[val]
        rows.append({"pid": pid, "hub": hubs[pid]["name"], "url": u, "kind": kind,
                     "doi": normalized_doi(doi), "title": title})  # fmt: skip
    meta = duckdb.connect(str(META_DB), read_only=True)
    dois = sorted({r["doi"] for r in rows if r["doi"]})
    info = {}
    if dois:
        meta.execute("CREATE TEMP TABLE qd (doi VARCHAR)")
        meta.executemany("INSERT INTO qd VALUES (?)", [[d] for d in dois])
        for d, st, wt, fld, sub, yr, oaurl, oapdf in meta.execute(
            "SELECT qd.doi, w.oa_status, w.work_type, w.field_name, w.subfield, w.pub_year, "
            "w.oa_url, w.oa_pdf FROM qd JOIN works_meta w ON lower(w.doi) = qd.doi"
        ).fetchall():
            info[d] = {"oa_status": st, "work_type": wt, "field": fld, "subfield": sub,
                       "year": yr, "oa_url": oaurl, "oa_pdf": oapdf}  # fmt: skip
    for r in rows:
        r.update(info.get(r["doi"], {}))
        r["known"] = bool(r["doi"] and r["doi"] in known_dois) or bool(
            r["title"] and norm_title(r["title"]) in known_titles
        )
    with open(out / "leads.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(hubs)} hubs, {len(rows)} links -> {out / 'leads.jsonl'}")
    return cmd_report(a)


def is_open(r: dict) -> bool:
    return str(r.get("oa_status") or "") in (
        "gold",
        "green",
        "hybrid",
        "bronze",
        "diamond",
    )


def cmd_report(a) -> int:
    out = Path(a.out)
    rows = [json.loads(x) for x in open(out / "leads.jsonl", encoding="utf-8")]
    kinds = collections.Counter(r["kind"] for r in rows)
    works = {}
    for r in rows:
        if r["doi"]:
            works.setdefault(r["doi"], r)
    new = {d: r for d, r in works.items() if not r["known"]}
    new_oa = {d: r for d, r in new.items() if is_open(r)}
    new_oa_fit = {d: r for d, r in new_oa.items() if r.get("field") in CORPUS_FIELDS}
    new_closed_fit = {
        d: r
        for d, r in new.items()
        if not is_open(r) and r.get("oa_status") and r.get("field") in CORPUS_FIELDS
    }
    hubs = sorted({r["pid"] for r in rows})
    print(f"hubs {len(hubs)}; links {len(rows)} by kind {dict(kinds)}")
    print(f"distinct works {len(works)}: known {len(works) - len(new)}, new {len(new)} "
          f"(open {len(new_oa)}, open in corpus fields {len(new_oa_fit)}; closed in corpus fields "
          f"{len(new_closed_fit)}; not in the mirror {sum(1 for r in new.values() if not r.get('oa_status'))})")  # fmt: skip
    print(f"per hub: {len(new_oa_fit) / max(1, len(hubs)):.1f} new open on-topic works")
    print(
        "new open, by field:",
        collections.Counter(r.get("field") for r in new_oa.values()).most_common(8),
    )
    per = collections.defaultdict(set)
    for r in rows:
        if r["doi"] in new_oa_fit:
            per[r["hub"]].add(r["doi"])
    print("top hubs:", sorted(((len(v), k) for k, v in per.items()), reverse=True)[:12])
    return 0


# ── abstracts + relevance labels (operator, 2026-10-09) ─────────────


def candidate_works(out: Path) -> dict[str, dict]:
    """New works in the corpus's fields, open or closed, with their hubs."""
    works: dict[str, dict] = {}
    for line in open(out / "leads.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if not r["doi"] or r["known"] or r.get("field") not in CORPUS_FIELDS:
            continue
        w = works.setdefault(r["doi"], {**r, "hubs": []})
        if r["hub"] not in w["hubs"]:
            w["hubs"].append(r["hub"])
    return works


def cmd_abstracts(a) -> int:
    """Title, venue, abstract for every candidate work from the OpenAlex API
    (50 DOIs per request, 1 credit each; works.jsonl, resumable)."""
    from agent.actions.scholarly_actions import _deinvert_abstract

    out = Path(a.out)
    path = out / "works.jsonl"
    have = set()
    if path.exists():
        have = {json.loads(x)["doi"] for x in open(path, encoding="utf-8")}
    works = candidate_works(out)
    todo = sorted(d for d in works if d not in have)
    print(f"{len(works):,} candidate works, {len(todo):,} to fetch")
    select = "id,doi,title,abstract_inverted_index,publication_year,primary_location,language,type"

    async def fetch(fx) -> int:
        for i in range(0, len(todo), 50):
            batch = todo[i : i + 50]
            results, why = await openalex_works(fx, batch, select)
            if why:
                print(f"  batch {i // 50}: {why}; stopping (re-run resumes)")
                return 1
            got = {}
            for x in results:
                src = (x.get("primary_location") or {}).get("source") or {}
                got[normalized_doi(x.get("doi"))] = {
                    "openalex_id": x.get("id"), "title": x.get("title") or "",
                    "abstract": _deinvert_abstract(x.get("abstract_inverted_index")),
                    "year": x.get("publication_year"), "venue": src.get("display_name") or "",
                    "language": x.get("language") or "", "type": x.get("type") or "",
                }  # fmt: skip
            with open(path, "a", encoding="utf-8") as fh:
                for d in batch:
                    w = works[d]
                    fh.write(json.dumps({
                        "doi": d, "hubs": w["hubs"], "oa_status": w.get("oa_status"), "field": w.get("field"),
                        "subfield": w.get("subfield"), "oa_url": w.get("oa_url"), "oa_pdf": w.get("oa_pdf"),
                        **got.get(d, {"title": w.get("title") or "", "abstract": ""}),
                    }, ensure_ascii=False) + "\n")  # fmt: skip
        return 0

    if todo and asyncio.run(fetch(_effects(out))):
        return 1
    n = sum(1 for _ in open(path, encoding="utf-8"))
    print(f"works.jsonl: {n:,} rows")
    return 0


def cmd_labels_prep(a) -> int:
    """~60-work markdown batches for a Sonnet relevance pass (the intake
    brief), ids in key_map.json."""
    out = Path(a.out)
    d = out / "labels" / a.pass_name if a.pass_name else out / "labels"
    d.mkdir(parents=True, exist_ok=True)
    done = set()
    if (out / "labelled.jsonl").exists():
        done = {
            r["doi"]
            for r in map(json.loads, open(out / "labelled.jsonl", encoding="utf-8"))
            if r.get("label")
        }
    works = [
        w
        for w in map(json.loads, open(out / "works.jsonl", encoding="utf-8"))
        if w["doi"] not in done
    ]
    works.sort(key=lambda w: w["doi"])
    ids = {w["doi"]: f"w{n:04d}" for n, w in enumerate(works)}
    json.dump({"ids": ids}, open(d / "key_map.json", "w"), indent=1)
    for b in range(0, len(works), a.size):
        L = []
        for w in works[b : b + a.size]:
            ab = (
                " ".join(str(w.get("abstract") or "").split())[:1500] or "(no abstract)"
            )
            L += [f"## {ids[w['doi']]}", f"Title: {' '.join(str(w.get('title') or '').split())}",
                  f"Venue: {w.get('venue') or '-'} | Year: {w.get('year') or '-'}", f"Abstract: {ab}", ""]  # fmt: skip
        (d / f"batch_{b // a.size:02d}.md").write_text("\n".join(L), encoding="utf-8")
    n = (len(works) + a.size - 1) // a.size
    print(f"{len(works):,} works -> {n} batches in {d}")
    return 0


def cmd_labels_merge(a) -> int:
    """Clean label files only (the intake's repeated-reason rule) -> labels on
    works.jsonl rows (labelled.jsonl) and a yield table."""
    import tools.manual_intake as intake

    out = Path(a.out)
    got = {}
    # every pass: labels/ (the pilot) and labels/<pass>/, each with its own ids
    for km in sorted(
        (out / "labels").glob("**/key_map.json"), key=lambda p: p.stat().st_mtime
    ):
        d = km.parent
        by_id = {v: k for k, v in json.load(open(km))["ids"].items()}
        for f in sorted(d.glob("labels_*.jsonl"), key=lambda p: p.stat().st_mtime):
            rows, why = intake._label_files_ok(f)
            if why:
                print(f"  {f.relative_to(out)}: REJECTED -- {why}")
            for r in rows:
                if r["id"] in by_id:
                    got[by_id[r["id"]]] = r
    works = [json.loads(x) for x in open(out / "works.jsonl", encoding="utf-8")]
    with open(out / "labelled.jsonl", "w", encoding="utf-8") as fh:
        for w in works:
            lab = got.get(w["doi"]) or {}
            fh.write(json.dumps({**w, "label": lab.get("label") or "", "form": lab.get("form") or "",
                                 "reason": lab.get("reason") or ""}, ensure_ascii=False) + "\n")  # fmt: skip
    tab = collections.Counter(
        (
            got.get(w["doi"], {}).get("label") or "unlabeled",
            "open" if is_open(w) else "closed",
        )
        for w in works
    )
    print(f"labelled {len(got):,} of {len(works):,}")
    for lab in ("core", "relevant", "peripheral", "off-topic", "unlabeled"):
        print(
            f"  {lab:10s} open {tab[(lab, 'open')]:5d}   closed {tab[(lab, 'closed')]:5d}"
        )
    return 0


# ── booking (operator, 2026-10-09) ──────────────────────────────────
#
# WHERE A LEAD ENTERS. The catalog phase that acquires "candidate" records
# closed with the corpus goal (2026-09-01), so a candidate would sit idle.
# A lead enters the way the OpenAlex new leads did (b1fadfc): cataloged +
# oa_unresolved with its OpenAlex locations marked oa_new_leads -- the live
# recovery lane's tier 0 tries exactly those (download, then the landing
# page's citation_pdf_url). What it cannot fetch stays oa_unresolved: the
# operator's manual pile, its Sonnet label in priority_labels. A closed work
# books as closed (no automation re-works it; --pool both lists it).

BOOK_LABELS = ("core", "relevant")
_OPEN = ("gold", "green", "hybrid", "bronze", "diamond")


def book_record(work: dict, w: dict, now: str) -> dict:
    """One databank record for a labelled work (the pipeline's own OpenAlex
    normaliser + the lead state above)."""
    from agent.actions.scholarly_actions import _dedup_urls, _normalize_openalex

    rec = _normalize_openalex(work, "")
    oa_status = str(
        (work.get("open_access") or {}).get("oa_status") or w.get("oa_status") or ""
    )
    landing = [
        loc.get("landing_page_url")
        for loc in (work.get("locations") or [])
        if isinstance(loc, dict) and loc.get("is_oa")
    ]
    leads = [
        u
        for u in _dedup_urls(
            list(rec.get("oa_pdf_urls") or [])
            + [w.get("oa_pdf"), w.get("oa_url")]
            + landing
        )
        if u and "doi.org/" not in u
    ]
    open_ = oa_status in _OPEN
    rec.update(
        status="cataloged", discovery_method="benchchem_refs", updated_at=now,
        benchchem={"hubs": w.get("hubs") or [], "label": w.get("label"), "form": w.get("form"),
                   "reason": w.get("reason"), "oa_status": oa_status},
    )  # fmt: skip
    if open_ and leads:
        rec.update(
            access_status="oa_unresolved", oa_pdf_urls=leads, oa_pdf_url=leads[0],
            oa_new_leads=leads, oa_lead_source="benchchem_refs (OpenAlex locations) 2026-10-09",
            failure_reason="benchchem lead: OpenAlex open-access locations not yet tried",
        )  # fmt: skip
    elif open_:
        rec.update(access_status="oa_unresolved",
                   failure_reason="benchchem lead: open per OpenAlex, no fetchable location")  # fmt: skip
    else:
        rec.update(
            access_status="closed", failure_reason="benchchem lead: closed per OpenAlex"
        )
    return rec


def cmd_book(a) -> int:
    # INTAKE HOLD (agent/milestones.py): every corpus milestone is met and the
    # mission closed intake; new papers would only lengthen the owed queue.
    from agent.milestones import intake_hold

    if intake_hold(str(WS)) is not None and not getattr(a, "force", False):
        print(
            "REFUSED: the mission's milestones are met and intake is closed "
            "(.agent/intake_hold.json); pass --force to book leads anyway"
        )
        return 2
    out = Path(a.out)
    from agent.actions.scholarly_actions import _OPENALEX_SELECT

    labelled = [json.loads(x) for x in open(out / "labelled.jsonl", encoding="utf-8")]
    pick = [w for w in labelled if w.get("label") in BOOK_LABELS]
    known_dois, known_titles = databank_index()
    keys = set(jsonl_rows(WS / DATABANK_PATH, required=True))
    todo, seen_t = [], set()
    for w in sorted(pick, key=lambda w: (w.get("type") != "article", w["doi"])):
        t = norm_title(w.get("title") or "")
        if w["doi"] in known_dois or (t and (t in known_titles or t in seen_t)):
            continue
        seen_t.add(t)
        todo.append(w)
    cache = out / "works_full.jsonl"
    full = {}
    if cache.exists():
        for x in open(cache, encoding="utf-8"):
            r = json.loads(x)
            full[r["_doi"]] = r
    need = [w["doi"] for w in todo if w["doi"] not in full]

    async def fetch(fx) -> str:
        for i in range(0, len(need), 50):
            results, why = await openalex_works(fx, need[i : i + 50], _OPENALEX_SELECT)
            if why:
                return why
            with open(cache, "a", encoding="utf-8") as fh:
                for x in results:
                    x["_doi"] = normalized_doi(x.get("doi"))
                    full[x["_doi"]] = x
                    fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        return ""

    why = asyncio.run(fetch(_effects(out))) if need else ""
    if why:
        print(f"OpenAlex: {why}; stopping (a re-run resumes from {cache.name})")
        return 1
    now = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    rows, labels, missing = [], [], 0
    for w in todo:
        work = full.get(w["doi"])
        if not work:
            missing += 1
            continue
        rec = book_record(work, w, now)
        if rec["paper_key"] in keys:
            continue
        keys.add(rec["paper_key"])
        rows.append(rec)
        labels.append({"key": rec["paper_key"], "label": w["label"], "form": w.get("form") or "",
                       "reason": str(w.get("reason") or "")[:160], "model": "sonnet",
                       "pass": "benchchem_refs", "at": now})  # fmt: skip
    tab = collections.Counter(
        (r["benchchem"]["label"], r["access_status"], bool(r.get("oa_new_leads")))
        for r in rows
    )
    print(f"{len(pick):,} core/relevant labelled; {len(pick) - len(todo):,} already in the databank or twins; "
          f"{missing} without an OpenAlex work; {len(rows):,} to book")  # fmt: skip
    for k, n in sorted(tab.items()):
        print(f"  {k[0]:9s} {k[1]:14s} leads={k[2]!s:5s} {n:5d}")
    if not a.apply:
        print("(dry run: nothing written; --apply books them)")
        return 0
    # ONE write on an O_APPEND descriptor: safe beside the live mission
    blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode(
        "utf-8"
    )
    fd = os.open(WS / "databank" / "papers.jsonl", os.O_WRONLY | os.O_APPEND)
    try:
        os.write(fd, blob)
    finally:
        os.close(fd)
    with open(
        WS / "manual_intake" / "priority_labels.jsonl", "a", encoding="utf-8"
    ) as fh:
        for r in labels:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"booked {len(rows):,} records and their labels")
    return 0


def main() -> int:
    global DELAY_S
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument(
        "--delay",
        type=float,
        default=DELAY_S,
        help="seconds between fetches (minimum 10)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crawl")
    c.add_argument(
        "--seed", action="append", default=[], help="product id, e.g. b1169984"
    )
    c.add_argument("--max-hubs", type=int, default=50)
    c.add_argument("--max-fetches", type=int, default=120)
    c.add_argument(
        "--from-index",
        action="store_true",
        help="seed with every mineral-named product",
    )
    ix = sub.add_parser("index", help="walk the product-name index (resumable)")
    ix.add_argument("--letters", default="")
    sub.add_parser("resolve")
    sub.add_parser("report")
    sub.add_parser("abstracts")
    lp = sub.add_parser("labels-prep")
    lp.add_argument("--size", type=int, default=60)
    lp.add_argument(
        "--pass", dest="pass_name", default="", help="batch folder under labels/"
    )
    sub.add_parser("labels-merge")
    bk = sub.add_parser("book")
    bk.add_argument("--apply", action="store_true")
    bk.add_argument(
        "--force",
        action="store_true",
        help="book even while the milestones hold intake closed",
    )
    a = ap.parse_args()
    DELAY_S = max(DELAY_S, a.delay)
    if a.cmd == "crawl" and not a.seed and not a.from_index:
        a.seed = ["b1169984"]
    return {
        "crawl": cmd_crawl,
        "index": cmd_index,
        "resolve": cmd_resolve,
        "report": cmd_report,
        "abstracts": cmd_abstracts,
        "labels-prep": cmd_labels_prep,
        "labels-merge": cmd_labels_merge,
        "book": cmd_book,
    }[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
