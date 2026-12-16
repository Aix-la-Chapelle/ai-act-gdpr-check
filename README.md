# ai-act-gdpr-check

A RAG assistant that answers questions about the **EU AI Act** and the **GDPR** from the official texts, with citations. In progress: an agentic workflow on top of it that checks a proposed AI use case step by step and drafts a cited assessment for human review.

> **Not legal advice.** The output is a draft for a reviewer (for example legal, data protection or IT security). Only the texts published in the Official Journal of the European Union are authentic.

**Status: version 0.3.0, work in progress.** What works today: getting both regulations from EUR-Lex and splitting them into citable chunks (checked against the real texts), local hybrid search with open embedding models, a measured retrieval test, a Q&A that answers only from the retrieved sources, and an HTTP API (FastAPI) that runs in Docker. The agent follows (see [Roadmap](#roadmap)).

## Why

A small local model asked "In two sentences: what is the EU AI Act?" (`llama3.2:3b`, December 2026) answered that it is *"a proposed regulation"*. It was adopted as Regulation (EU) 2024/1689 and has been in force since 1 August 2024. A model answering from its training data alone can be out of date and cannot say where an answer comes from. Here the model may answer only from retrieved articles of the current text and must cite them; the code checks the citations, and without sources the model is not asked at all.

## What it will do (planned)

A department describes an AI use case, for example *"HR wants an AI to pre-screen job applications"*. The agent:

1. asks follow-up questions when information is missing,
2. proposes an AI Act risk class with the articles and annex points it relies on,
3. checks GDPR points: personal data, legal basis, whether a data protection impact assessment is likely needed,
4. lists the resulting obligations as a checklist, each with its source,
5. stops for human approval: nothing is final without a reviewer.

A plain Q&A mode answers questions about both texts, always with citations.

## Design

| Part | Choice | Status | Why |
|---|---|---|---|
| Legal texts | EUR-Lex, split per article paragraph and annex point | built | Every chunk is a precise citation, e.g. `EU AI Act (Regulation (EU) 2024/1689), Article 5(1)` |
| Search | Hybrid: embeddings from open Hugging Face models plus BM25 keywords, optional reranking | built, measured | See [Measuring retrieval](#measuring-retrieval) |
| Vector database | Qdrant (local, Docker) | built | Open source, runs locally |
| | Azure AI Search as a second backend | planned | |
| Language model | Ollama (local) | built | Keeps all data on the machine |
| | Azure OpenAI as a switch | planned | The cloud as an option, not a requirement |
| Agent | LangGraph | planned | Explicit steps, follow-up questions, human approval |
| API | FastAPI, in Docker | built | A service other systems can call; see [HTTP API](#http-api) |
| | C# client with Semantic Kernel | planned | Integration from .NET |

### Measured on a laptop (CPU only)

4th-generation Intel Core laptop CPU, 16 GB RAM, no usable GPU, `llama3.2:3b` in Ollama (Docker):

| | Rate |
|---|---|
| Reading the prompt | 25.8 tokens/s |
| Writing the answer | 9.3 tokens/s |

Reading the prompt is the bottleneck: about 2,000 tokens of retrieved law text take roughly 80 seconds before the first word of the answer. So retrieval has to be precise (a few short chunks, at most 1,500 characters each), not generous. Larger models run on Azure OpenAI or a rented GPU (planned, with measurements).

## Security and privacy

- **Local by default.** Ollama and Qdrant listen on `127.0.0.1` only. Neither has a password by default, and Docker port mappings bypass the host firewall.
- **Qdrant usage statistics are switched off** (`QDRANT__TELEMETRY_DISABLED`); the open-source image sends anonymized statistics by default.
- **No secrets in the repository.** Settings come from `.env` (not committed); keys from files with `chmod 600`. `.env.example` shows the names only.
- **No legal texts or derived data in the repository.** Each user downloads the texts from EUR-Lex; `data/` is ignored by git.
- **Inputs are checked:** downloads are accepted only from `europa.eu` hosts, a page that is not the regulation (for example a bot-check page) is not saved, the parse must match the known number of articles and annexes, and the SHA-256 and date of each text used are recorded in `data/raw/manifest.json`.
- **Tests never use the network.** Real network access in a test raises an error.
- **Services only over safe connections:** `OLLAMA_URL` and `QDRANT_URL` accept plain `http` only for this computer; anything else must be `https`.
- **Use only invented examples** when trying the tool, especially with a cloud model.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q

aicheck fetch    # try to download both texts from EUR-Lex into data/raw/
aicheck parse    # split them into chunks in data/processed/*.jsonl and check the result
```

**EUR-Lex usually refuses scripted downloads** (an empty `HTTP 202` bot-check page). `aicheck fetch` then saves nothing and prints the manual way, which always works:

1. Open the text in a browser: [AI Act](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32024R1689), [GDPR](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679).
2. Select all (Ctrl+A), copy, paste into a text editor.
3. Save as `data/raw/ai_act.txt` and `data/raw/gdpr.txt`, then run `aicheck parse`.

A page saved from the browser as `data/raw/ai_act.html` or `data/raw/gdpr.html` works too. "Save as" can produce an empty file for the same bot-check reason; `aicheck parse` ignores empty files.

`aicheck parse` compares its result with the known structure and fails on any mismatch. Result on the texts copied from EUR-Lex on 16 December 2026:

| Text | Articles | Annexes | Chunks | Longest chunk |
|---|---|---|---|---|
| AI Act | 113 of 113 | 13 of 13 | 665 | 1,491 characters |
| GDPR | 99 of 99 | none | 413 | 1,494 characters |

The copied text and the saved HTML pages gave identical chunks (same ids, text and titles).

Each chunk carries its citation, e.g. `EU AI Act (Regulation (EU) 2024/1689), Annex III, point 4` or `GDPR (Regulation (EU) 2016/679), Article 22(1)`, plus chapter and title.

**Known limits of the parser:** long paragraphs are split into parts at point boundaries, so a part may start with a sub-point such as `(i)` without the point above it; footnote markers such as `(12)` stay in the text; recitals are not used yet.

## Search and Q&A (local)

Start the local services and load the model once:

```bash
sudo docker compose up -d
sudo docker compose exec ollama ollama pull llama3.2:3b
```

Then:

```bash
aicheck index                       # embed all chunks into Qdrant (vectors and keywords)
aicheck search "Is CV screening high-risk?"
aicheck ask "Is CV screening high-risk?"
```

`aicheck ask` sends the question and the best 4 chunks to the local model, which must answer only from them and cite them as [1], [2]. The citations are checked: if the answer cites nothing, or cites a source it was not given, the **citation check fails** and the command exits with code 2. If the sources do not answer the question, the model must reply exactly `NO SOURCE FOUND`; only that exact reply counts as a refusal. No sources, no model call.

**What the check does not do:** it does not confirm that each cited source supports the statement (faithfulness). That stays with the reviewer for now; checking it automatically is on the roadmap.

**First answer on the laptop** (`llama3.2:3b`, dense search with `arctic-s`): asked *"Is software that filters job applications high-risk?"*, it answered yes, because of Annex III, point 4(a) (recruitment or selection), citing only that source. Correct, and 36.7 s in total (905 prompt tokens in 23.6 s, 53 answer tokens in 6.2 s). It ignored a source it was given, Article 6(3), which holds the exception for Annex III systems that pose no significant risk and the rule that profiling is always high-risk. A one-shot answer from a small model stops at the first fitting source; the planned agent checks these steps one by one.

### Search strategies

| Strategy | How it works |
|---|---|
| `dense` | Vector search with an embedding model: finds text with similar meaning |
| `bm25` | Keyword search: stemmed words, BM25 weights, inverse document frequency computed by Qdrant |
| `hybrid` | Both, merged inside Qdrant with reciprocal rank fusion (default) |
| `hybrid+rerank` | The best 20 hybrid results re-ordered by a small cross-encoder that reads question and chunk together |

### Measuring retrieval

[`eval/retrieval_questions.json`](eval/retrieval_questions.json) holds 20 questions worded as a business user would ask them, each with the article(s) a correct search must return. Every expected answer was checked against the parsed texts.

```bash
aicheck eval --embedder arctic-s,bge-base --strategy dense,bm25,hybrid,hybrid+rerank
```

For each model and strategy it prints hit@1 (right article first), hit@4 (right article among the 4 sources the language model sees), hit@20 (right article among the 20 candidates a reranker gets), MRR and time per query, and lists the misses. Details go to `out/eval/` (ignored by git).

**Embedding models**, run on the CPU with [fastembed](https://github.com/qdrant/fastembed) (ONNX, no PyTorch), downloaded once into `models/` without a Hugging Face account and with Hugging Face telemetry switched off. Query and document prefixes follow each model card.

| Key | Hugging Face model | Size | Licence |
|---|---|---|---|
| `minilm` | sentence-transformers/all-MiniLM-L6-v2 | 90 MB | Apache-2.0 |
| `bge-small` | BAAI/bge-small-en-v1.5 | 67 MB | MIT |
| `arctic-s` | snowflake/snowflake-arctic-embed-s | 130 MB | Apache-2.0 |
| `bge-base` | BAAI/bge-base-en-v1.5 | 210 MB | MIT |
| `nomic-q` | nomic-ai/nomic-embed-text-v1.5-Q | 130 MB | Apache-2.0 |

**Rerankers:** `minilm-l6` (Xenova/ms-marco-MiniLM-L-6-v2, 80 MB, Apache-2.0, default), `minilm-l12` (Xenova/ms-marco-MiniLM-L-12-v2, 120 MB, Apache-2.0), `jina-tiny` (jinaai/jina-reranker-v1-tiny-en, 130 MB, Apache-2.0).

#### Results so far (16 December 2026, 20 questions, laptop CPU)

Vector search alone (`dense`), all five models:

| Model | hit@1 | hit@4 | MRR | Seconds per query | Index time |
|---|---|---|---|---|---|
| minilm | 0.25 | 0.50 | 0.35 | 0.009 | 19 s |
| bge-small | 0.40 | 0.60 | 0.50 | 0.016 | 53 s |
| arctic-s | 0.25 | 0.65 | 0.42 | 0.015 | 38 s |
| bge-base | 0.45 | 0.65 | 0.52 | 0.036 | 145 s |
| nomic-q | 0.40 | 0.50 | 0.43 | 0.036 | 154 s |

A second run gave identical numbers. Even the best models miss the right article in 7 of 20 questions: they return an article on the same topic instead (deployer obligations: Article 25 instead of 26; start date: Article 111 instead of 113). Many legal articles sound alike.

All four strategies with the two best models (same 20 questions; hit@20 = right article among the 20 candidates):

| Model | Strategy | hit@1 | hit@4 | hit@20 | MRR | Seconds per query |
|---|---|---|---|---|---|---|
| arctic-s | dense | 0.25 | 0.65 | 0.90 | 0.42 | 0.016 |
| arctic-s | bm25 | 0.35 | 0.55 | 0.75 | 0.43 | 0.004 |
| **arctic-s** | **hybrid** | 0.35 | **0.70** | 0.90 | 0.49 | 0.016 |
| arctic-s | hybrid+rerank | 0.40 | 0.70 | 0.90 | 0.53 | 0.62 |
| bge-base | dense | 0.45 | 0.65 | 0.95 | 0.52 | 0.038 |
| bge-base | bm25 | 0.35 | 0.55 | 0.75 | 0.43 | 0.004 |
| bge-base | hybrid | 0.45 | 0.60 | 0.90 | 0.53 | 0.038 |
| bge-base | hybrid+rerank | 0.40 | 0.70 | 0.90 | 0.52 | 0.64 |

What the numbers say:

- **The right article is almost always found, but not ranked high enough.** It is among the top 20 in 18 or 19 of 20 questions, yet among the top 4 in at most 14. The weak point is ranking, not recall.
- **Keyword search finds what vector search misses, and the other way round.** Hybrid search gains one question for arctic-s and loses one for bge-base; with 20 questions that is within noise.
- **The reranker helps the first place a little, not the top 4.** It is a general web-search model (MS MARCO), not trained on legal text, and costs about 0.6 s per question on the laptop CPU.
- **Defaults: `arctic-s` with `hybrid`.** As good as the best combination on hit@4, indexes in 40 s instead of 145 s, and needs no reranker download. `hybrid+rerank` is one setting away.
- **One question is missed by every combination:** "Does a customer service chatbot have to tell people that they are talking to a machine?" The article says "informed that they are interacting with an AI system"; neither the words nor, apparently, the meaning match closely enough.

Next steps for retrieval, each to be measured the same way: more test questions (40), and targeted searches by the agent instead of one free-text search (for a risk check it knows to look at Article 5, Article 6 and Annex III).

With 20 questions, one question is 0.05; small differences are not meaningful.

## Pilot KPIs

What a pilot with a business unit would report, and what is measured so far. No time savings are claimed until they are measured with reviewers.

| KPI | How to measure | Measured so far |
|---|---|---|
| Time to a first draft | Wall-clock time per question or assessment | 36.7 s for one cited answer on a laptop CPU |
| Retrieval quality | hit@4 on the labelled questions | 0.70 (14 of 20) with `hybrid` |
| Risk-class accuracy | Share of labelled use cases classified correctly | Not yet (needs the agent) |
| Reviewer time saved | Reviewer minutes per assessment with and without the draft, same cases | Not yet (needs reviewers) |
| Draft acceptance | Share of drafts accepted without major changes | Not yet |
| Wrong-but-cited rate | Share of answers whose citation does not support the claim | Not yet (needs a faithfulness check) |

## HTTP API

The same search and cited answers as the CLI, as a service other systems can call. Interactive documentation at `http://127.0.0.1:8000/docs` once it runs.

```bash
aicheck serve                                   # on this computer only: http://127.0.0.1:8000
# or everything in containers (Ollama, Qdrant and the API):
sudo docker compose --profile app up -d --build
```

| Endpoint | Does |
|---|---|
| `GET /health` | Whether Qdrant, the index and Ollama are ready |
| `POST /search` | `{"question": "...", "k": 4}` → numbered sources with citation, title, score, URL and text |
| `POST /ask` | Same input → answer, citation check result, the sources and timings, plus the notice that it is a draft for human review |

```bash
curl -s http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Is software that filters job applications high-risk?"}'
```

Security defaults:

- listens on `127.0.0.1` only; in Docker the port is published on `127.0.0.1` only;
- optional API key: set `AICHECK_API_KEY_FILE` to a file with a key of at least 16 characters (`chmod 600`); every request except `/health` then needs the header `X-API-Key`, compared in constant time;
- input is validated (question length, `k` from 1 to 10); errors from Ollama or Qdrant return `503` with a short hint, without internals;
- questions and answers are not logged, and request logging is off;
- the container runs as a non-root user; inside Docker Compose, plain `http` is allowed only to the two service names `ollama` and `qdrant` (`AICHECK_ALLOW_HTTP_HOSTS`).

The index is built once with `aicheck index` (from the host, into the same Qdrant); the API only reads it.

**Checked on the laptop (16 December 2026):** the image builds in about 1 minute; in Compose, `/health` reported Qdrant, the index (1,078 chunks) and Ollama ready, and port 8000 listened on `127.0.0.1` only.

**A real answer from `/ask`, and what it shows.** Asked *"Is software that filters job applications high-risk?"*, the API returned Annex III, point 4 as source [1] (ranked first by both vector and keyword search) and a correct answer. Its second sentence, about informing workers' representatives and giving information to deployers, comes from sources [2] (Article 26(7)) and [3] (Article 13), but the model cited only [1]. The citation check passed, because [1] was a real source. That is the faithfulness gap described above: correct content, wrong attribution. A per-sentence check against the cited source is on the roadmap.

## Roadmap

1. **Version 1 (local):** embeddings and Qdrant, Q&A with citations (done in 0.2), FastAPI and Docker (done in 0.3), risk classification as an agent, about 10 labelled use cases.
2. **Version 2:** full intake flow with human approval, C# client with Semantic Kernel, Azure OpenAI and Azure AI Search, about 40 test cases.
3. **Version 3:** serving the model with vLLM on a rented GPU, measured against Ollama.

Each version reports measured results: correct risk class, correct articles cited, time per assessment.

Also planned: pinned image digests and authentication for Qdrant.

## Sources and licences

- **Legal texts:** © European Union, [EUR-Lex](https://eur-lex.europa.eu/). Regulation (EU) 2024/1689 (AI Act) and Regulation (EU) 2016/679 (GDPR). Reuse is authorised provided the source is acknowledged, under Commission Decision 2011/833/EU. Only the Official Journal of the European Union is authentic. The texts are not redistributed here.
- **Model:** Llama 3.2 3B is used under the Llama 3.2 Community License and Acceptable Use Policy. The policy's restriction for people and companies in the EU applies to the multimodal (vision) models, not to the 1B and 3B text models.
- **Code:** MIT, see [LICENSE](LICENSE).
