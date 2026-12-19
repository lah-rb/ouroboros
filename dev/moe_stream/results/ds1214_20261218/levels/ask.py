"""DeepSeek-V4.1-Flash-1214 with reasoning_head_swap: stateless completions at several thinking levels through a
booted server. Each row: what was asked, what the server says it served, how much it read, how much it reasoned."""
import json, sys, time, urllib.request
URL = "http://127.0.0.1:8008/graphql"
Q = ("query Completion($request: CompletionRequest!) { completion(request: $request) { text finished truncated "
     "promptTokens cachedPrefixTokens freshPrefillTokens generatedTokens reasoningTokens prefillMs decodeMs "
     "requestedEffort effortPoint endReason } }")
H = "{ health { status reasoningHeadReads reasoningHeadInstalls reasoningHeadKeptNoBand checkpointSpares } }"
PROMPT = ("A warehouse has three loading docks. Dock A clears a truck in 12 minutes, dock B in 18 and dock C in 9. "
          "Seven trucks arrive at once. What is the shortest time in which all seven can be cleared, and which dock "
          "takes which trucks? Give the answer in one short paragraph.")
def gql(query, variables=None):
    req = urllib.request.Request(URL, data=json.dumps({"query": query, "variables": variables or {}}).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())
rows = []
for label, effort in [("default (none asked)", None), ("100", 100), ("default again", None), ("10", 10), ("50", 50), ("0", 0), ("100 again", 100), ("75 asked", 75), ("default last", None)]:
    req = {"prompt": PROMPT, "maxTokens": 1200, "temperature": 0.0}
    if effort is not None: req["effort"] = effort
    t0 = time.time()
    out = gql(Q, {"request": req})
    if "errors" in out:
        print(label, "ERROR", str(out["errors"])[:300], flush=True); continue
    c = out["data"]["completion"]
    c["label"] = label; c["wall_s"] = round(time.time() - t0, 1)
    rows.append(c)
    print(f"{label:<22} asked {str(c['requestedEffort']):>4} served {str(c['effortPoint']):>4} | prompt {c['promptTokens']:>5} cached {c['cachedPrefixTokens']:>5} fresh {c['freshPrefillTokens']:>5} "
          f"prefill {c['prefillMs']/1000:5.1f} s | generated {c['generatedTokens']:>5} reasoning {c['reasoningTokens']:>5} decode {c['decodeMs']/1000:5.1f} s | end {c['endReason']} | answer {c['text'][:70]!r}", flush=True)
print("health:", json.dumps(gql(H).get("data", {}).get("health")))
json.dump(rows, open(sys.argv[1], "w"), indent=1)
same = [r["text"] for r in rows if r["label"].startswith("default")]
print("the default-level answers are identical:", len(set(same)) == 1, f"({len(same)} of them)")
same100 = [r["text"] for r in rows if r["label"].startswith("100")]
print("the two effort-100 answers are identical:", len(set(same100)) == 1)
