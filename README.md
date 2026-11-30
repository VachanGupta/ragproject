# RAG Project

A retrieval-augmented question-answering API. Documents are chunked, embedded
and stored in ChromaDB; each question is expanded into several search
queries, the candidates are reranked with a cross-encoder, and an LLM answers
from the top passages only. A small gold-set evaluation script measures
whether retrieval finds the right chunks.

## How a question is answered

```
query ─► Redis cache? ─hit─► cached answer
            │ miss
            ▼
   LLM rewrites the query into 3 search queries (+ the original)
            ▼
   ChromaDB: top 5 chunks per query, de-duplicated
            ▼
   cross-encoder reranks the candidates against the original query
            ▼
   top 3 chunks ─► LLM answers from that context only ─► cache 10 min
```

- **Multi-query retrieval** catches chunks a single embedding of the user's
  wording would miss.
- **Reranking** with `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each
  (question, chunk) pair jointly, which is more precise than vector distance
  alone.
- **Grounded answers:** the final prompt tells the model to answer only from
  the retrieved context and to say "I don't know" otherwise. Each response
  returns the source chunks and their IDs.
- `/chat` is rate-limited to 30 requests per minute per client.

## Stack

Python 3.11, FastAPI, ChromaDB, Sentence Transformers
(`all-MiniLM-L6-v2` embeddings), Groq (`llama-3.1-8b-instant`), Redis,
Docker Compose, Streamlit UI, pytest.

`models/` holds local copies of both models (Git LFS), saved by
`download_models.py`.

## Run

You need Docker and a Groq API key.

```bash
git clone https://github.com/VachanGupta/ragproject.git
cd ragproject
cp .env.template .env        # then set GROQ_API_KEY
docker compose up --build -d
```

The API is at http://127.0.0.1:8000 (interactive docs at `/docs`). Compose
also starts Postgres and MinIO, which are reserved for session and document
storage; the API does not use them yet.

### Ingest a document

Text is split into chunks on blank lines; chunk IDs are `<doc_id>_<n>`. This
is the sample document the evaluation set refers to:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "product-001",
    "text": "The new QuantumLeap X is a revolutionary smartphone with a 200MP camera. It features a holographic display and a self-charging battery that lasts for 100 hours.\n\nThe phone is made of durable titanium and is available in cosmic black and stardust silver. The QuantumLeap X is also water-resistant up to 50 meters."
  }'
```

### Ask a question

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the phone made of?"}'
```

### Streamlit UI

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py     # http://localhost:8501
```

## Tests and evaluation

```bash
pytest               # API tests
python run_eval.py   # needs the stack running and product-001 ingested
```

`run_eval.py` sends each question in `eval/gold_truth.jsonl` to `/chat` and
reports the **retrieval hit rate**: the share of questions for which at least
one expected chunk ID is among the chunks the answer was built from. It also
prints each generated answer next to the reference answer for manual review.

## Layout

```
app/main.py           API: ingestion, multi-query retrieval, reranking, generation
streamlit_app.py      chat UI
run_eval.py           gold-set retrieval evaluation
eval/                 evaluation questions with expected chunk IDs
models/               bundled embedding and reranker models (Git LFS)
tests/                API tests
```
