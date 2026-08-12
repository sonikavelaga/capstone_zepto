# Module 3 — Zepto Support Assistant

## Objective

This module implements the required offline-first Zepto support assistant:

ingestion → embedding → retrieval → generation

The graded baseline uses the default `MOCK_LLM` behavior. No LLM API key is required for the graded path.

## Installation

From the repository root:

```powershell
python -m pip install -r support_assistant/requirements.txt
```

The first use of `all-MiniLM-L6-v2` may download the embedding model. The required mock path makes no LLM API call.

## Run examples

```powershell
cd support_assistant
python demo.py
```

This creates `example_calls.txt` with one retrieval example and one general-question example.

## Run FastAPI

From `support_assistant`:

```powershell
uvicorn main:app --reload
```

Endpoint:

```text
POST /ask
```

Example request:

```json
{"query":"What is the delivery fee for an order below INR 149?"}
```

Example general request:

```json
{"query":"What is the capital of India?"}
```

The actual JSON responses are recorded in `example_calls.txt` after running `demo.py`.

## Corpus

The `docs` directory contains exactly the eight required Zepto policy documents. Each document is used as one chunk.

## Architecture

```text
docs/*.txt
   |
   v
Ingestion and one-document chunks
   |
   v
SentenceTransformer all-MiniLM-L6-v2
   |
   v
ChromaDB collection: zepto_policies
   |
   v
LangGraph classify_intent
   |-------------------------------|
   | policy_question                | general_question
   v                                v
retrieve_and_answer              direct_answer
   |                                |
   v                                v
top-3 Chroma retrieval             fixed mock response
   |
   v
final Pydantic response
```

`PolicyStore.index_documents()` handles ingestion and embedding. The persistent ChromaDB collection stores the vectors. `retrieve_and_answer` embeds the query and retrieves the top three chunks using cosine similarity. The same node generates the policy response, while `direct_answer` handles general questions.

The `MOCK_LLM` toggle affects classification and generation. With `MOCK_LLM` unset or equal to `1`, classification uses the required keyword heuristic, policy answers use the retrieved top-chunk template, and general questions use the fixed canned response. No LLM network call is made. With `MOCK_LLM=0`, the optional real path calls Groq, uses the structured prompt, and retries invalid JSON output up to two additional times.

## Structured prompt

The prompt in `main.py` contains all required skeleton parts:

- Role
- Context
- Task
- Format
- Length

It also contains an explicit negative constraint telling the assistant not to use information outside the supplied context and a few-shot example about the standard delivery fee.

## Structured response

The Pydantic response contains:

```text
answer: string
sources: list[string]
confidence: float from 0 to 1
```

Mock policy responses contain the retrieved document IDs in `sources`. General responses have an empty source list. Mock confidence is `1.0`.

## Docker

Build:

```powershell
docker build -t zepto-support ./support_assistant
```

Run:

```powershell
docker run --rm -p 7860:7860 zepto-support
```

The container runs the FastAPI application with `MOCK_LLM=1` and serves `POST /ask` on port 7860.

## Optional real LLM

The required submission does not need a real LLM. The optional path can be enabled with:

```text
MOCK_LLM=0
```

and a `GROQ_API_KEY` environment variable. The key must never be hardcoded or committed.
