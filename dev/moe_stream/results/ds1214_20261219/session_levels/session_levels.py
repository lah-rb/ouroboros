"""DeepSeek-V4.1-Flash-1214 through a booted server: sessions whose turns ask different thinking levels. Each row:
what the turn asked, the level the server says it served and the head it ran on, what it read, how long it reasoned.
Session 1 plants a fact, changes level five times and asks for the fact; session 2 changes level over a body
shorter than the raw window (the exact route: a replay).  argv: out.json"""
import json, sys, time, urllib.request

URL = "http://127.0.0.1:8008/graphql"
FIELDS = ("finished truncated promptTokens cachedPrefixTokens freshPrefillTokens generatedTokens reasoningTokens "
          "prefillMs decodeMs requestedEffort effortPoint headEffortPoint endReason")
Q = ("query($sid:String!,$p:String!,$m:Int!,$e:Int,$t:Float){sessionCompletion(request:{sessionId:$sid,prompt:$p,"
     "maxTokens:$m,temperature:$t,effort:$e}){text " + FIELDS + "}}")
H = ("{ health { status reasoningHeadReads reasoningHeadInstalls reasoningHeadSplices reasoningHeadReplays "
     "reasoningHeadKeptNoBand reasoningHeadKeptNotThinking reasoningHeadKeptUnequalLength reasoningHeadKeptCopyFailed "
     "checkpointCaptures checkpointRestores checkpointRestoreFailures } }")

def gql(query, variables=None, timeout=3600):
    req = urllib.request.Request(URL, data=json.dumps({"query": query, "variables": variables or {}}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def health():
    return gql(H).get("data", {}).get("health")

LONG = [
    (10, "Remember this for later: the dome's passphrase tonight is BRASS-41. Now a small task. A calibration lamp "
         "loses 4 percent of its brightness every 100 hours. After how many whole hours is it first below 80 percent "
         "of its original brightness? Show the arithmetic briefly."),
    (10, "Three filters are stored in bays 2, 5 and 7. The red filter is not in bay 2, the blue filter is in a higher "
         "bay than the green one, and bay 5 does not hold the green filter. Which filter is in which bay?"),
    (100, "The dome log has exposures at 21:14, 21:52, 22:31 and 23:09. If each exposure and its readout take 23 "
          "minutes, which gaps between exposures were longer than the readout alone explains, and by how much?"),
    (50, "A truck leaves the depot at 06:15 carrying 48 crates. It drops a third of them at the first stop and half "
         "of what is left at the second. How many crates reach the third stop?"),
    (None, "Two pumps fill a tank in 6 hours together; the first alone takes 10 hours. How long does the second "
           "alone take?"),
    (0, "In one sentence: what colour is a clear daytime sky?"),
    (50, "What was the dome's passphrase I gave you at the start? Answer with the passphrase alone."),
]
SHORT = [
    (None, "Reply with the single word: ready."),
    (30, "A shelf holds 7 red and 5 blue boxes. Two are removed at random. What is the chance both are red?"),
    (None, "And the chance that both are blue?"),
]

def session(name, turns, max_tokens):
    sid = gql("mutation{startSession(config:{ttlSeconds:7200}){sessionId}}")["data"]["startSession"]["sessionId"]
    rows = []
    try:
        for i, (effort, prompt) in enumerate(turns):
            before, t0 = health(), time.time()
            out = gql(Q, {"sid": sid, "p": prompt, "m": max_tokens, "e": effort, "t": 0.0})
            wall = round(time.time() - t0, 1)
            if out.get("errors"):
                rows.append({"session": name, "turn": i, "asked": effort, "error": str(out["errors"])[:400], "wall_s": wall})
                print(f"{name} turn {i} ERROR {str(out['errors'])[:300]}", flush=True)
                break
            c = out["data"]["sessionCompletion"]
            after = health()
            moved = {k[len("reasoningHead"):]: after[k] - before[k] for k in after
                     if k.startswith("reasoningHead") and after[k] != before[k]}
            c.update({"session": name, "turn": i, "asked": effort, "wall_s": wall, "head_ops": moved})
            rows.append(c)
            print(f"{name} turn {i} asked {str(effort):>4} served {str(c['effortPoint']):>4} head {str(c['headEffortPoint']):>4} | "
                  f"cached {c['cachedPrefixTokens']:>5} fresh {c['freshPrefillTokens']:>5} prefill {c['prefillMs']/1000:5.1f} s | "
                  f"gen {c['generatedTokens']:>5} reasoning {c['reasoningTokens']:>5} decode {c['decodeMs']/1000:6.1f} s | "
                  f"wall {wall:6.1f} s | {moved} | {c['text'][:60]!r}", flush=True)
    finally:
        gql("mutation($s:String!){endSession(sessionId:$s)}", {"s": sid}, timeout=120)
    return rows

rows = session("long", LONG, 4000) + session("short", SHORT, 2000)
print("health:", json.dumps(health()))
json.dump(rows, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
last = [r for r in rows if r["session"] == "long" and r["turn"] == len(LONG) - 1]
print("the passphrase came back:", bool(last) and "BRASS-41" in (last[0].get("text") or ""))
