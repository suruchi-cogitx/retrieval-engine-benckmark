# Testing the retrieval server

The server stores text chunks you upload, turns each one into an embedding, and
finds the chunks that best answer a question. Your collections are private:
other testers cannot see them.

You need:

- **Address:** https://charbroil-veteran-sasquatch.ngrok-free.dev
- **API key:** sent to you separately. Keep it private.

This is a test server running on a laptop. Do not upload confidential data.

## In the browser (about 2 minutes)

1. Open the address. The first time, ngrok shows a warning page: click **Visit Site**.
2. Enter your API key and press **Show my collections**.
3. Create a collection, for example `my-test`. Names use lowercase letters, digits, `-` and `_`.
4. Download the **sample file** (link in *How to test* at the top of the page) and upload it.
5. Search, for example:
   - *How long do I have to return an online order?* (expected at the top: `returns-1`)
   - *How do I find what is filling my disk?* (expected: `linux-disk-1`)
   - *Can I get a refund on a sale item?* (expected: `returns-2`)
6. Upload the same file again. Every chunk should be **unchanged**, with **0 texts embedded**.
7. Optional: change only a `source` value in the file and upload it. That chunk
   should be **metadata updated**, still with 0 texts embedded.

## File format

A JSON list of chunks. Each needs a unique `chunk_id` and a `text`. Every
other field is stored as metadata and shown with the search results.

```json
[
  {
    "chunk_id": "returns-1",
    "text": "Online orders can be returned within 30 days of delivery. Items must be unworn, with the original tags attached.",
    "source": "returns-policy.md",
    "section": "Online returns"
  },
  {
    "chunk_id": "care-1",
    "text": "Wash wool jumpers by hand in cool water with a wool detergent. Dry them flat, away from direct heat.",
    "source": "garment-care.md"
  }
]
```

Uploading a chunk ID again with **new text** replaces that chunk. With the
**same text and new metadata**, only the metadata changes.

## The metrics on the page

| Metric | Meaning |
|---|---|
| Embedding time / speed | Turning uploaded texts into vectors |
| Indexing and saving | Adding the vectors to the index and saving everything to disk |
| Question embedding | Turning your question into a vector |
| Vector search | Finding the closest chunks in the index |
| Server time | Everything the server did for the request |
| Round trip, with network | Server time plus the trip over the internet |
| Score | Similarity between question and chunk: higher is better |

## Limits

At most 20 collections, 256 chunks per request (the page sends 128 at a time),
20,000 characters per chunk, 500 characters per question and 20 results per
search. Only one upload runs at a time across all testers. If another one is
running, the page waits and tries again.

## Optional: the API with curl

```bash
export KEY='your API key'
URL=https://charbroil-veteran-sasquatch.ngrok-free.dev

curl -s -X POST $URL/collections -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" -d '{"name": "api-test"}'

curl -s -X POST $URL/collections/api-test/chunks -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"chunks": [{"chunk_id": "c1", "text": "Keep frozen food at minus 18 degrees.", "metadata": {"source": "notes"}}]}'

curl -s -X POST $URL/collections/api-test/search -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" -d '{"question": "How cold should a freezer be?", "top_k": 3}'
```

### Embeddings only

`POST /embeddings` returns the vectors of your texts. It needs no collection,
and the texts and vectors are not stored.

```bash
curl -s -X POST $URL/embeddings -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"input_type": "document", "inputs": ["Keep frozen food at minus 18 degrees.", "Wash wool by hand."]}'
```

The reply has `input_type`, `model`, `dimensions` (768) and `embeddings`, with
one vector per text in the order you sent them.

- Use `"input_type": "document"` for texts you want to find, and `"query"` for
  questions. The same text gets a different vector for each.
- Send 1 to 16 texts per request: up to 20,000 characters for a document and
  500 for a query. Texts that are too long are refused, never cut off.
- Every vector has length 1, so the dot product of two vectors is their cosine
  similarity. Negative numbers inside a vector are normal.
- Status 503 means the server is busy: try again shortly.

### Embeddings for a chunk file

`POST /embeddings/chunks` takes a chunk file as it is (see *File format*) and
returns a vector for each chunk. Nothing is stored.

```bash
curl -s -X POST $URL/embeddings/chunks -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" --data-binary @sample-chunks.json
```

The reply has `model`, `dimensions` and `results`: one `chunk_id` and
`embedding` per chunk, in the order of the file.

- Send 1 to 256 chunks per request, each with a unique `chunk_id` and a `text`
  of up to 20,000 characters. Split larger files into several requests.
- Only `text` is embedded, always as a document. Other fields are ignored.
- If one chunk fails, the whole request fails.
- Status 503 means an upload or another embedding request is running: try again
  shortly.

## Please report back

- What worked and what did not, with any error message shown.
- The metrics of one upload and one search.
- Anything confusing on the page.
