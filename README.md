# Company Policy Q&A Assistant (RAG with citations)

A small service that answers employee questions using only the Kestrel Nova Ltd policy documents. Every answer cites the document and section it came from. If the documents do not contain the answer, the service says so instead of guessing.

## Project structure

```
main.py                  FastAPI service: GET /health and POST /ask
evaluate.py              Runs the 15 test questions and writes results.csv
app/ingestion.py         Loads the policy files and splits them into chunks
app/vector_store.py      Embedding model and in-memory vector store
app/rag.py               Retrieval, prompt, LLM call and citation checking
data/policies/           The 10 policy documents (.md)
data/test_questions.csv  The 15 test questions
results.csv              Evaluation results
```

## Setup

Requires Python 3.10 or newer and a free Groq API key from https://console.groq.com.

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API key
cp .env.example .env            # Windows: copy .env.example .env
# then open .env and replace your_groq_api_key_here with your key

# 4. Start the service (listens on port 8000)
python main.py
```

The first start downloads the embedding model (about 90 MB), so it needs internet once. The service is ready when the terminal shows `Application startup complete`.

To use another port, set `PORT` in `.env` (for example `PORT=9000`).

## Using the API

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How much paternity leave do I get?"}'
```

Request and response formats follow `API_CONTRACT.md`.

## Models used

| Purpose | Model |
|---|---|
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers, runs locally, free) |
| Answer generation | `openai/gpt-oss-120b` via Groq, temperature 0 |

## Design choices

**How documents are split.** Each policy is first split at its `##` headings, so every chunk belongs to exactly one top-level section. The section number (for example `4` from `## 4. Accommodation`) is stored with the chunk, which gives the `section` value for citations directly. Long sections would then be split into pieces of about 800 characters with 100 characters of overlap; in the provided policies every section is shorter than that, so each chunk is one complete section (48 chunks in total). The intro text before the first `##` heading (disclaimer and title) is skipped, because it has no section number to cite and contains no policy rules.

**Embedding model.** `all-MiniLM-L6-v2` is small, fast, runs on a normal laptop without a GPU, and needs no API key. With only 10 short documents, a larger model is not needed. The vector store (Chroma) is kept in memory and rebuilt at each start, which takes a few seconds and avoids duplicate chunks from repeated runs.

**How many chunks are retrieved.** The 5 most similar chunks (`k=5`). Some questions need two documents (for example hotel limits from the travel policy plus approvals from the expense policy), so retrieving only 1–2 chunks would miss the second document. More than 5 adds unrelated text that can confuse the model.

**How refusal works.** The service refuses (`answered: false`, empty `citations`) in three cases:

- no chunks are retrieved;
- the model reports that the context does not contain the answer;
- the model answers, but none of its quotes can be found word for word in the retrieved chunks.

Every citation is checked in code before it is returned: the `doc_id` and `section` must match a retrieved chunk, and the quote must appear in that chunk's text (ignoring Markdown symbols and extra spaces, like the graders' check). Citations that fail are dropped. If none are left, the answer is not backed by the documents, so the service refuses instead of returning an unsupported answer.

**Errors.** If the model provider fails or returns something that cannot be read, the service returns `500` with `{"error": "..."}`, never a `200` refusal. Missing, empty or too-long questions return `422` with `{"error": "..."}`. Each model call has a 15-second timeout with up to two retries, which keeps every request under the 60-second limit and usually recovers from short rate-limit errors.

## Evaluation

With the service running, in a second terminal:

```bash
python evaluate.py
```

This sends all 15 questions in `data/test_questions.csv` to `POST /ask` and writes `results.csv`. It waits 15 seconds between questions to stay under the Groq free plan limit (8,000 tokens per minute), so a full run takes about 4 minutes. The `outcome` and `notes` columns are filled in by hand after checking each answer against the policy documents.

## Known limitations and possible improvements

- **Multi-document questions.** Retrieval embeds the whole question once, so when a question has two parts about different policies, the closer policy can fill the top results and the second one is missed (Q11). Splitting the question into sub-questions and retrieving for each, or following cross-references such as "claimed under the Expense Reimbursement Policy (FIN-01)", would help.
- **Yes/no verdicts on conditional rules.** The model sometimes gives a flat "No" when the policy says "only with approval" (Q10). A prompt rule asking it to state conditions instead of a bare yes/no would help.
- **Similarity-only retrieval.** A question worded very differently from the policy text can miss the right chunk. Adding keyword search (hybrid search) would make retrieval more robust.
- **Strict quote check.** Citations that do not match the source word for word are dropped, which prevents unsupported answers but can turn a correct answer into a refusal if the model paraphrases its quote.
- **Rate limits.** On the Groq free plan (8,000 tokens per minute), many questions within one minute can hit the limit; the service then returns a `500` error after its retries.

## Results

Final run of `evaluate.py` on all 15 test questions (details and notes in `results.csv`):

| Outcome | Count |
|---|---|
| Correct answers (`correct`) | 10 |
| Correct refusals (`correct_refusal`) | 3 |
| Failures | 2 (both `partially_correct`) |
| **Total** | **15** |

All three questions not covered by the documents (pension, dogs, stock options) were correctly refused, and there were no invented answers (`missed_refusal`) or wrong refusals.

**Failures:**

- **Q10 (`partially_correct`):** the answer opens with "No", but the policy does not forbid keeping the gift. Gifts above NGN 15,000 must be declared to Compliance within 5 working days, and Compliance decides whether it may be kept. The details and citation were correct; only the opening verdict was wrong.
- **Q11 (`partially_correct`):** the hotel-limit part was correct (NGN 80,000 per night), but the answer said the policy does not specify who approves the claim. Expense policy section 3 requires line manager and Finance approval for items above NGN 50,000. This is a two-document question: the travel policy matched the question best and the expense approvals section was not used.

An earlier run returned a `500` error for Q15 because the evaluation sent questions too fast for the Groq free plan rate limit. The service correctly returned an error rather than a fake refusal. Adding a pause between questions in `evaluate.py` and one more model retry fixed it.
