#!/usr/bin/python3 -I
"""One local structured generation. An agreement check is not proof of correctness."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
from pathlib import Path
import sys
import time

STATUS = Path("/run/kettle-coexist/status.json")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def strict(text, preserve_numbers=False):
    def unique(pairs):
        result = dict(pairs)
        need(len(result) == len(pairs), "duplicate JSON key")
        return result

    def finite(text):
        result = float(text)
        need(math.isfinite(result), "nonfinite number")
        return result

    if preserve_numbers:
        # Each numeric token becomes a tuple. A decoded JSON list cannot be
        # confused with a tuple, even when it contains the same characters.
        def number(token):
            finite(token)
            return ("number", token)
        return json.loads(text, object_pairs_hook=unique, parse_float=number,
                          parse_int=number, parse_constant=finite)
    return json.loads(text, object_pairs_hook=unique, parse_float=finite,
                      parse_constant=finite)


def ready():
    state = strict(STATUS.read_bytes())
    need(state["test_ok"] is True and state["level"] == 0
         and 0 <= time.time() - state["ts"] < 3, "guard not ready")


def exchange(port, route, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request("POST" if payload else "GET", route,
                     body=json.dumps(payload) if payload else None,
                     headers={"Content-Type": "application/json"})
        with conn.getresponse() as response:
            need(response.status == 200, f"local service HTTP {response.status}")
            data = response.read(4194305)
            need(len(data) <= 4194304, "response too large")
            return strict(data)
    finally:
        conn.close()


def discover(port):
    records = exchange(port, "/v1/models")["data"]
    target = "glimmer" if port == 18081 else "kat-coder"
    need(len(records) == 1, "unexpected model count")
    name = records[0]["id"]
    need(isinstance(name, str) and [key for key in ("kat-coder", "glimmer")
         if key in name.lower()] == [target], "ambiguous or unexpected model")
    slots = exchange(port, "/slots")
    need(any(s["is_processing"] is False for s in slots), "no free slot")
    return records[0]["id"]


def request(model, prompt, kind, budget):
    messages = [{"role": "user", "content": prompt}]
    data = dict(model=model, messages=messages, stream=False, temperature=0, seed=123,
                max_tokens=budget, cache_prompt=False)
    if "glimmer" in model.lower():
        data["max_tokens"] = max(2048, budget)
    else:
        data["chat_template_kwargs"] = {"enable_thinking": False}
        fmt = "Python source" if kind == "python" else "JSON"
        messages.insert(0, dict(role="system", content="You output only raw " + fmt +
            ". Your whole reply goes straight into a parser. No Markdown fences or commentary. "
            "Preserve every character that was not requested to change."))
        if kind != "python":
            schema = ({"type":"array", "items":{}} if kind == "array"
                      else {"type":"object", "additionalProperties":True})
            data["response_format"] = {"type":"json_schema","json_schema":{
                "name":"result","strict":True,"schema":schema}}
    return data


def validate(result, kind):
    need(len(result["choices"]) == 1, "expected one answer")
    choice = result["choices"][0]
    msg = choice["message"]
    need(choice["finish_reason"] == "stop" and not any(msg.get(field) for field in
         ("tool_calls", "function_call", "refusal")), "incomplete answer or tool call")
    text = msg["content"]
    need(isinstance(text, str) and text.strip() and "\ufffd" not in text
         and not text.lstrip().startswith("~~~") and not text.lstrip().startswith("```"),
         "empty or malformed answer")
    if kind == "python":
        tree = ast.parse(text)
        need(bool(tree.body), "empty Python")
        compile(tree, "<answer>", "exec", dont_inherit=True)
        # Preserve comments, literal spellings and layout in agreement checks.
        key = text.removesuffix("\n")
    else:
        obj = strict(text, preserve_numbers=True)
        need(type(obj) is (list if kind == "array" else dict), "wrong JSON root")
        key = obj
    return text, key


def generate(prompt, kind, budget, agree):
    need(0 < len(prompt) <= 65536 and prompt.strip(), "empty or oversized prompt")
    need(1 <= budget <= 4096, "invalid answer budget")
    ready()
    ports = [18082, 18081] if agree else [18082]
    jobs = [(p, request(discover(p), prompt, kind, budget)) for p in ports]
    ready()
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(exchange, p, "/v1/chat/completions", payload) for p,payload in jobs]
        replies = []
        for future, (_, payload) in zip(futures, jobs):
            reply = future.result()
            need(reply.get("model") == payload["model"], "model changed during request")
            replies.append(validate(reply, kind))
    ready()
    need(not agree or replies[0][1] == replies[1][1], "models disagree, review required")
    return replies[0][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("python", "object", "array"))
    parser.add_argument("--agree", action="store_true", help="require a matching Glimmer answer")
    parser.add_argument("--tokens", type=int, default=192)
    args = parser.parse_args()
    try:
        sys.stdout.write(generate(sys.stdin.read(65537), args.kind, args.tokens, args.agree))
    except (OSError, ValueError, SyntaxError, OverflowError, RecursionError, KeyError,
            IndexError, TypeError, http.client.HTTPException) as error:
        msg = str(error) if type(error) is ValueError else type(error).__name__
        print("No checked output —", msg, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
