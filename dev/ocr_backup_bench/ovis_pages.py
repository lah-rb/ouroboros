"""OvisOCR2 whole-page reads through a CPU llama-server (thinking off, greedy, official prompt)."""

import base64
import json
import os
import sys
import time
import urllib.request

B = os.path.dirname(os.path.abspath(__file__))  # pages/ (PNG renders) are regenerated, not committed
PROMPT = open(os.path.join(B, "ovis_prompt.txt")).read().strip()
only = sys.argv[1] if len(sys.argv) > 1 else ""

for m in json.load(open(os.path.join(B, "pages.json"))):
    n = m["png"][:-4]
    if only and only not in n:
        continue
    out = os.path.join(B, "ovis", n + ".txt")
    if os.path.exists(out) and os.path.getsize(out):
        continue
    img = base64.b64encode(open(os.path.join(B, "pages", m["png"]), "rb").read()).decode()
    body = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
            {"type": "text", "text": "\n" + PROMPT}]}],
        "temperature": 0, "max_tokens": 8000,
        "chat_template_kwargs": {"enable_thinking": False},
    }  # fmt: skip
    t0 = time.time()
    # a standalone llama-server started for the bench (port 8095) -- not the LLMVP shim
    req = urllib.request.Request("http://127.0.0.1:8095/v1/chat/completions", data=json.dumps(body).encode(),  # not the LLMVP shim
                                 headers={"content-type": "application/json"})  # fmt: skip
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.loads(r.read())
        msg = d["choices"][0]["message"]
        text = msg.get("content") or ""
        if msg.get("reasoning_content"):
            text = "<<REASONING>>" + msg["reasoning_content"] + "<</REASONING>>\n" + text
        u = d.get("usage") or {}
    except Exception as e:  # noqa: BLE001
        text, u = f"<<ERROR {e}>>", {}
    open(out, "w", encoding="utf-8").write(text)
    print(f"{n} {time.time() - t0:.0f}s {len(text)} chars prompt_tok {u.get('prompt_tokens')} gen_tok {u.get('completion_tokens')}", flush=True)
print("OVISDONE", flush=True)
