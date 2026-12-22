#!/usr/bin/env python3
"""Asks every question of a ground-truth file against a collection, and reports
how often an expected chunk was found, plus the server's timings.

Uses only the Python standard library. The API key is read from the
RETRIEVAL_KEY environment variable.

--save writes the results to a file, and --compare checks a later run against
it, for example to confirm that a restart changed nothing.

The v2 questions are drafts, so these numbers are a check that the pipeline
works, not a final evaluation.

Example:
    python3 scripts/search_questions.py --collection v2 \
        --questions ../retrieval-dataset-v2/ground_truth.json \
        --save artifacts/server-check/before.json
"""

import argparse
import json
import os
import statistics
import sys
import urllib.error
import urllib.request

# Scores may differ in the last digits after rounding; anything more is a change.
SCORE_TOLERANCE = 1e-6


def call(server, method, path, key, body=None, timeout=60):
    """Sends one request. Returns the status and the JSON reply."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(server.rstrip("/") + path, data=data, method=method)
    request.add_header("Authorization", f"Bearer {key}")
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


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--collection", required=True)
    parser.add_argument("--questions", required=True, help="ground_truth.json of the dataset")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--save", help="write the results to this file")
    parser.add_argument("--compare", help="compare with results saved earlier")
    args = parser.parse_args()

    key = os.environ.get("RETRIEVAL_KEY")
    if not key:
        sys.exit("Set RETRIEVAL_KEY to your API key first.")
    with open(args.questions, encoding="utf-8") as file:
        questions = json.load(file)

    path = f"/collections/{args.collection}/search"
    results = {}
    ranks = []
    timings = {"embedding_ms": [], "search_ms": [], "total_ms": []}
    for question in questions:
        body = {"question": question["question"], "top_k": args.top_k}
        status, reply = call(args.server, "POST", path, key, body)
        if status != 200:
            sys.exit(f"{question['question_id']} failed: {status} {reply.get('error')}")
        found = [(r["chunk_id"], r["score"]) for r in reply["results"]]
        results[question["question_id"]] = found
        for name, values in timings.items():
            values.append(reply[name])

        expected = set(question["expected_relevant_chunk_ids"])
        rank = next((i + 1 for i, (chunk_id, _) in enumerate(found) if chunk_id in expected), None)
        ranks.append(rank)

    count = len(questions)
    print(f"{count} questions, top_k {args.top_k} (draft questions: results are provisional)")
    for k in (1, 5, args.top_k):
        hits = sum(1 for r in ranks if r is not None and r <= k)
        print(f"  expected chunk in top {k:>2}: {hits:>4} of {count} ({100 * hits / count:.1f}%)")
    mrr = sum(1 / r for r in ranks if r is not None) / count
    print(f"  mean reciprocal rank: {mrr:.3f}")
    for name, values in timings.items():
        print(
            f"  {name:<13} median {statistics.median(values):7.2f}  "
            f"p95 {percentile(values, 0.95):7.2f}  max {max(values):7.2f}"
        )

    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=1)
        print(f"Saved the results to {args.save}")

    if args.compare:
        with open(args.compare, encoding="utf-8") as file:
            earlier = json.load(file)
        same_order = 0
        largest_difference = 0.0
        for question_id, found in results.items():
            before = earlier.get(question_id, [])
            if [c for c, _ in found] == [c for c, _ in before]:
                same_order += 1
                for (_, now), (_, then) in zip(found, before):
                    largest_difference = max(largest_difference, abs(now - then))
        print(f"Compared with {args.compare}:")
        print(f"  same chunks in the same order: {same_order} of {len(results)}")
        print(f"  largest score difference among those: {largest_difference:.2e}")
        if same_order != len(results) or largest_difference > SCORE_TOLERANCE:
            print("  DIFFERENT from the earlier run")
            sys.exit(1)
        print("  identical to the earlier run")


if __name__ == "__main__":
    main()
