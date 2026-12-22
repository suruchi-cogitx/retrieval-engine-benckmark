#!/usr/bin/env python3
"""Uploads a chunk file to a collection on the retrieval server, in batches.

Uses only the Python standard library. The API key is read from the
RETRIEVAL_KEY environment variable, never from the command line, so it does
not end up in the shell history.

Each batch is stored completely or not at all. Running the script again is
safe: chunks that are already stored come back as "unchanged" and are not
embedded again.

Example:
    python3 scripts/upload_chunks.py --collection v2 --create \
        --chunks ../retrieval-dataset-v2/chunks.json
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter

BUSY_RETRIES = 30
BUSY_WAIT_SECONDS = 2


def call(server, method, path, key, body=None, timeout=600):
    """Sends one request. Returns the status and the JSON reply."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(server.rstrip("/") + path, data=data, method=method)
    request.add_header("Authorization", f"Bearer {key}")
    # Lets requests through ngrok's free-plan warning page.
    request.add_header("ngrok-skip-browser-warning", "1")
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            return error.code, json.loads(raw)
        except ValueError:
            return error.code, {"error": raw.decode(errors="replace")}


def to_upload(chunk, tag):
    """chunk_id and text as they are; every other field becomes metadata."""
    metadata = {k: v for k, v in chunk.items() if k not in ("chunk_id", "text")}
    if tag is not None:
        metadata["tag"] = tag
    return {"chunk_id": chunk["chunk_id"], "text": chunk["text"], "metadata": metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--collection", required=True)
    parser.add_argument("--chunks", required=True, help="JSON list of chunks with chunk_id and text")
    parser.add_argument("--batch", type=int, default=128, help="chunks per request (at most 256)")
    parser.add_argument("--limit", type=int, help="upload only the first N chunks")
    parser.add_argument("--create", action="store_true", help="create the collection first if needed")
    parser.add_argument("--tag", help="add metadata tag=TAG to every chunk (tests metadata-only updates)")
    args = parser.parse_args()

    key = os.environ.get("RETRIEVAL_KEY")
    if not key:
        sys.exit("Set RETRIEVAL_KEY to your API key first.")

    with open(args.chunks, encoding="utf-8") as file:
        chunks = json.load(file)
    if args.limit is not None:
        chunks = chunks[: args.limit]
    print(f"{len(chunks)} chunks from {args.chunks}")

    if args.create:
        status, reply = call(args.server, "POST", "/collections", key, {"name": args.collection})
        if status == 201:
            print(f"Created collection {args.collection}")
        elif status == 409:
            print(f"Collection {args.collection} exists already; adding to it")
        else:
            sys.exit(f"Cannot create the collection: {status} {reply.get('error')}")

    path = f"/collections/{args.collection}/chunks"
    changes = Counter()
    embedded = 0
    embedding_ms = 0.0
    start = time.monotonic()
    batches = [chunks[i : i + args.batch] for i in range(0, len(chunks), args.batch)]

    for number, batch in enumerate(batches, start=1):
        body = {"chunks": [to_upload(c, args.tag) for c in batch]}
        for _ in range(BUSY_RETRIES):
            status, reply = call(args.server, "POST", path, key, body)
            # Only "another upload is running" is worth waiting for.
            if status == 503 and "another upload" in str(reply.get("error")):
                time.sleep(BUSY_WAIT_SECONDS)
                continue
            break
        if status != 200:
            print(f"Batch {number} of {len(batches)} failed: {status} {reply.get('error')}")
            print(f"Batches 1 to {number - 1} are stored; batch {number} stored nothing.")
            print("Fix the problem and run the same command again: stored chunks are skipped.")
            sys.exit(1)

        changes.update(r["change"] for r in reply["results"])
        embedded += reply["embedded"]
        embedding_ms += reply["embedding_ms"]
        print(
            f"Batch {number}/{len(batches)}: {len(batch)} chunks, embedded {reply['embedded']}, "
            f"embedding {reply['embedding_ms']:.0f} ms, commit {reply['commit_ms']:.0f} ms"
        )

    seconds = time.monotonic() - start
    print()
    print(f"Done in {seconds:.1f} s: {dict(sorted(changes.items()))}")
    print(f"Embedded {embedded} texts in {embedding_ms / 1000:.1f} s of embedding time")
    if embedded:
        print(f"{embedded / (embedding_ms / 1000):.1f} texts per second while embedding")


if __name__ == "__main__":
    main()
