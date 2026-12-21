#!/usr/bin/env python3
"""Check by hand that llama-server returns sensible EmbeddingGemma2 vectors.

Start llama-server first, then run: python3 scripts/check_llama_server.py
The address and prefixes match config/benchmark.toml.
"""
import json
import math
import urllib.request

URL = "http://127.0.0.1:8099/v1/embeddings"
DOCUMENT_PREFIX = "title: none | text: "
QUERY_PREFIX = "task: search result | query: "

QUERY = "How do I find out what is using up my disk space?"
DOCUMENTS = [
    "Use the du command to list which directories consume the most storage.",
    "Swap extends memory by moving inactive pages to a drive.",
    "Wash red cotton shirts in cold water to protect the colour.",
]


def embed(texts):
    body = json.dumps({"input": texts}).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.load(response)["data"]
    return [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]


def similarity(a, b):
    return sum(x * y for x, y in zip(a, b))


query = embed([QUERY_PREFIX + QUERY])[0]
documents = embed([DOCUMENT_PREFIX + text for text in DOCUMENTS])

print("Vectors received:", 1 + len(documents))
print("Dimensions:      ", sorted({len(v) for v in [query] + documents}))
print("Vector lengths:  ", ["%.4f" % math.sqrt(similarity(v, v)) for v in [query] + documents])
print("\nQuery:", QUERY)
for text, vector in zip(DOCUMENTS, documents):
    print("  %.3f  %s" % (similarity(query, vector), text))
