#!/usr/bin/env python3
"""Counts the tokens of every chunk, with the document prefix, using
llama-server's own tokenizer. Shows the context size llama-server needs so
that no chunk is refused.

Uses only the Python standard library. Start llama-server first.

Example:
    python3 scripts/count_tokens.py --chunks ../retrieval-dataset-v2/chunks.json
"""

import argparse
import json
import urllib.request

# Must match config/server.toml.
DOCUMENT_PREFIX = "title: none | text: "


def count(url, text):
    body = json.dumps({"content": DOCUMENT_PREFIX + text, "add_special": True}).encode()
    request = urllib.request.Request(url + "/tokenize", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return len(json.load(response)["tokens"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8099")
    parser.add_argument("--chunks", required=True)
    args = parser.parse_args()

    with open(args.chunks, encoding="utf-8") as file:
        chunks = json.load(file)
    tokens = sorted(((count(args.url, c["text"]), c["chunk_id"]) for c in chunks), reverse=True)

    print(f"{len(tokens)} chunks")
    for limit in (512, 1024, 2048):
        over = sum(1 for n, _ in tokens if n > limit)
        print(f"  more than {limit:>4} tokens: {over}")
    print("Longest:")
    for n, chunk_id in tokens[:5]:
        print(f"  {chunk_id}: {n} tokens")


if __name__ == "__main__":
    main()
