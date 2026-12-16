# ai-act-gdpr-check

Ask a question about the **EU AI Act** or the **GDPR** and get an answer drawn only from the official texts, with every statement tied to an article you can check. It runs entirely on a laptop. The next step is an agent that takes a proposed AI use case and works through the law step by step, ending in a cited draft for a human reviewer.

> **Not legal advice.** Everything this tool produces is a draft for a reviewer, for example from legal, data protection or IT security. Only the texts published in the Official Journal of the European Union are authentic.

## Why I built this

Before writing any code, I asked a small local model a simple question: *"In two sentences: what is the EU AI Act?"* It answered that the AI Act is *"a proposed regulation"*. It is not. It was adopted as Regulation (EU) 2024/1689 and has been in force since 1 August 2024. The model was answering from old training data, and it had no way to say where its answer came from.

That is the problem in a nutshell. When a department wants to use an AI tool ("HR wants an AI to pre-screen job applications"), someone has to check it against the AI Act and the GDPR. That check needs the current text and exact references, not a confident summary from memory. So in this project the model may answer only from articles it has just retrieved, it must cite them, and the code checks those citations. If nothing relevant is found, the model is not asked at all.

## Where it stands (version 0.3.0)

**Works today**

- Both regulations, taken from EUR-Lex and split into 1,078 citable pieces, one per article paragraph or annex point. The parser checks itself against the known structure of each law.
- Hybrid search (meaning plus keywords) in a local Qdrant database, compared across five open embedding models and four search strategies on 20 test questions.
- Cited answers from a local model (Ollama), with a citation check and a strict refusal rule.
- The same as an HTTP API (FastAPI) that runs in Docker.

**In progress**

- An agent (LangGraph) that checks a use case step by step: prohibited practices, the high-risk list, the exceptions, GDPR points. It asks follow-up questions when information is missing, and waits for human approval.
- Then Azure OpenAI as an optional cloud model and a small C# client (Semantic Kernel). See [What's next](#whats-next).

## What I learned so far

- **Finding the right article is not the hard part; ranking it is.** The correct article is among the top 20 results for 18 or 19 of 20 questions, but among the top 4 (what the model actually sees) for at most 14. Many legal articles sound alike: asked about the obligations of companies that *use* a high-risk system, vector search returned Article 25 instead of Article 26.
- **Meaning and keywords fail on different questions, so I use both.** Vector search found the start date of the AI Act; keyword search missed it. Keyword search found the definition of an "AI system"; vector search missed it. Combined, the best setup gets 14 of 20, against 13 for vectors alone and 11 for keywords alone. A larger embedding model (`bge-base`, twice the vector size) did not do better.
- **On a laptop CPU, reading the sources costs more time than writing the answer.** One real question: 905 prompt tokens read in 23.6 s, a 53-token answer written in 6.2 s. That is why the pieces are kept short (at most 1,500 characters) and only the best 4 go to the model.
- **A citation check catches invented sources, but not wrong attribution.** In a real API answer, the model stated facts from sources [2] and [3] but cited only [1]. The content was right, the check passed (because [1] was a real source), and the attribution was wrong. That is why I describe the check as a *citation* check, not as verification. A per-sentence check against the cited source is on the list.
- **A small model answering in one go stops at the first fitting source.** Asked whether CV-screening software is high-risk, it correctly cited Annex III, point 4, but ignored Article 6(3) in the same set of sources: the exception for low-risk cases and the rule that profiling is always high-risk. This is the main reason for the agent: it will check those steps one by one instead of hoping the model notices them.

## How it works

**Once, to set up**

1. **Get the texts** (`fetch.py`, `sources.py`). EUR-Lex usually blocks scripts, so the reliable way is to copy or save the page from a browser. Downloads are accepted only from `europa.eu`, a bot-check page is never saved, and the SHA-256 and date of each text are recorded.
2. **Split them into citable pieces** (`parse.py`). Article headings are accepted only in their expected order, so a quoted "Article 1" inside an amendment is not mistaken for a real one. Signatures, footnotes and page footers are dropped. The parse must find exactly 113 articles and 13 annexes in the AI Act and 99 articles in the GDPR, or it writes nothing.
3. **Index each piece twice** (`embed.py`, `bm25.py`, `store.py`): as a vector, from an open Hugging Face model (default `snowflake/snowflake-arctic-embed-s`), and as BM25 keywords. Both go into Qdrant, running locally.

**For every question**

4. **Hybrid search** (`store.py`, `retrieve.py`). Both searches run, and Qdrant merges them with reciprocal rank fusion, which uses rank positions rather than raw scores, because the two scores are on different scales. The best 4 pieces go on.
5. **Answer** (`answer.py`). The local model (`llama3.2:3b` in Ollama) gets the numbered sources and strict rules: use only these, cite them as [1], [2], and if they do not answer the question, reply exactly `NO SOURCE FOUND`. Temperature 0, so the same question gives the same answer.
6. **Check** (`answer.py`). If the answer cites nothing, or cites a source it was not given, the citation check fails. Only the exact refusal counts as a refusal.

**Measuring** (`evaluate.py`, [`eval/retrieval_questions.json`](eval/retrieval_questions.json)): 20 questions worded as a business user would ask them, each with the article a correct search must return. I checked every expected answer against the parsed texts before using it.

## Try it

You need Python 3.10 or later and Docker.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

**1. Get the texts.** `aicheck fetch` tries to download them. EUR-Lex usually answers scripts with an empty bot-check page (`HTTP 202`); then nothing is saved and the tool prints the manual way, which always works:

- open the [AI Act](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32024R1689) and the [GDPR](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679) in a browser,
- select all, copy, paste into a text editor, and save as `data/raw/ai_act.txt` and `data/raw/gdpr.txt`.

A page saved from the browser as `data/raw/ai_act.html` or `data/raw/gdpr.html` works too. "Save as" can produce an empty file for the same bot-check reason; empty files are ignored.

**2. Parse, start the services, index:**

```bash
aicheck parse
sudo docker compose up -d
sudo docker compose exec ollama ollama pull llama3.2:3b
aicheck index
```

**3. Ask:**

```bash
aicheck search "Is CV screening high-risk?"
aicheck ask "Is CV screening high-risk?"
```

**4. Or run it as an API**, on this computer only, with interactive docs at `http://127.0.0.1:8000/docs`:

```bash
aicheck serve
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

The index is built once with `aicheck index`; the API only reads it.

**5. Measure retrieval yourself:**

```bash
aicheck eval --embedder arctic-s,bge-base --strategy dense,bm25,hybrid,hybrid+rerank
```

It prints, per model and strategy, how often the right article comes first (hit@1), is among the 4 sources the model sees (hit@4), or is among 20 candidates (hit@20), plus MRR, time per query and every miss. Details go to `out/eval/`, which git ignores.

## The evidence

All measured on 16 December 2026 on a laptop: a 4th-generation Intel Core CPU, 16 GB RAM, no usable GPU.

### Parsing

| Text | Articles | Annexes | Pieces | Longest piece |
|---|---|---|---|---|
| AI Act | 113 of 113 | 13 of 13 | 665 | 1,491 characters |
| GDPR | 99 of 99 | none | 413 | 1,494 characters |

The copied text and the saved HTML pages gave identical pieces (same ids, text and titles), which suggests the parser follows the structure of the law rather than the quirks of one file format. Each piece carries its citation, for example `EU AI Act (Regulation (EU) 2024/1689), Annex III, point 4`.

### Choosing an embedding model

Vector search alone, five open models from Hugging Face, run on the CPU with [fastembed](https://github.com/qdrant/fastembed) (ONNX, no PyTorch, no Hugging Face account, telemetry off):

| Key | Hugging Face model | Size | Licence | hit@1 | hit@4 | MRR | Seconds per query | Index time |
|---|---|---|---|---|---|---|---|---|
| `minilm` | sentence-transformers/all-MiniLM-L6-v2 | 90 MB | Apache-2.0 | 0.25 | 0.50 | 0.35 | 0.009 | 19 s |
| `bge-small` | BAAI/bge-small-en-v1.5 | 67 MB | MIT | 0.40 | 0.60 | 0.50 | 0.016 | 53 s |
| `arctic-s` | snowflake/snowflake-arctic-embed-s | 130 MB | Apache-2.0 | 0.25 | 0.65 | 0.42 | 0.015 | 38 s |
| `bge-base` | BAAI/bge-base-en-v1.5 | 210 MB | MIT | 0.45 | 0.65 | 0.52 | 0.036 | 145 s |
| `nomic-q` | nomic-ai/nomic-embed-text-v1.5-Q | 130 MB | Apache-2.0 | 0.40 | 0.50 | 0.43 | 0.036 | 154 s |

A second run gave identical numbers. Query and document prefixes follow each model card.

### Choosing a search strategy

| Strategy | How it works |
|---|---|
| `dense` | Vector search: finds text with similar meaning |
| `bm25` | Keyword search: stemmed words, BM25 weights, inverse document frequency computed by Qdrant |
| `hybrid` | Both, merged inside Qdrant with reciprocal rank fusion (default) |
| `hybrid+rerank` | The best 20 hybrid results re-ordered by a small cross-encoder that reads question and piece together |

The two best models with every strategy:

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

**The default is `arctic-s` with `hybrid`.** It matches the best combination on hit@4, indexes in 40 s instead of 145 s, and needs no reranker. The reranker (`Xenova/ms-marco-MiniLM-L-6-v2`, trained on web search, not legal text) improves first place a little but not the top 4, and costs about 0.6 s per question. It is one setting away (`hybrid+rerank`); two alternatives are included (`minilm-l12`, `jina-tiny`).

One question is missed by every combination: *"Does a customer service chatbot have to tell people that they are talking to a machine?"* The article says people must be *"informed that they are interacting with an AI system"*; neither the words nor, apparently, the meaning are close enough.

With 20 questions, one question is 0.05, so small differences are noise. Growing the set to 40 is next.

### Answers

**First answer**, in the CLI, with vector search: *"Is software that filters job applications high-risk?"* The model said yes, because of Annex III, point 4(a) (recruitment or selection), and cited only that source. Correct, in 36.7 s in total. It ignored Article 6(3), which was among its sources (see [What I learned](#what-i-learned-so-far)).

**Same question through the API**, with hybrid search: Annex III, point 4 came back as source [1], and the answer was correct. But its second sentence, about informing workers' representatives and giving information to deployers, comes from sources [2] (Article 26(7)) and [3] (Article 13), while the model cited only [1]. The citation check passed. Correct content, wrong attribution: the clearest example of what the check does not catch.

**The API in Docker:** the image builds in about 1 minute; `/health` reported Qdrant, the index (1,078 pieces) and Ollama ready; port 8000 listened on `127.0.0.1` only.

### Pilot KPIs

What a pilot with a business unit would report. No time savings are claimed until they are measured with real reviewers.

| KPI | How to measure | Measured so far |
|---|---|---|
| Time to a first draft | Wall-clock time per question or assessment | 36.7 s for one cited answer on a laptop CPU |
| Retrieval quality | hit@4 on the labelled questions | 0.70 (14 of 20) with `hybrid` |
| Risk-class accuracy | Share of labelled use cases classified correctly | Not yet (needs the agent) |
| Reviewer time saved | Reviewer minutes per assessment with and without the draft, same cases | Not yet (needs reviewers) |
| Draft acceptance | Share of drafts accepted without major changes | Not yet |
| Wrong-but-cited rate | Share of answers whose citation does not support the claim | Not yet (needs a faithfulness check) |

## Security and privacy

A tool for compliance questions should not leak data itself, so these are defaults, not options:

- **Local by default.** Ollama, Qdrant and the API are reachable only from this computer: their ports are published on `127.0.0.1`, and `aicheck serve` listens there by default. Ollama and Qdrant have no password by default, and Docker port mappings bypass the host firewall.
- **No unencrypted traffic to other machines.** `OLLAMA_URL` and `QDRANT_URL` accept plain `http` only for this computer; anything else must be `https`. Inside Docker Compose, the only exceptions are the two service names `ollama` and `qdrant` (`AICHECK_ALLOW_HTTP_HOSTS`).
- **Nothing phones home.** Qdrant usage statistics and Hugging Face telemetry are switched off; models download without a Hugging Face account.
- **No secrets in the repository.** Settings come from `.env` (ignored by git); keys come from files with `chmod 600`; `.env.example` shows the names only.
- **Optional API key.** Set `AICHECK_API_KEY_FILE` to a file with a key of at least 16 characters; every request except `/health` then needs the header `X-API-Key`, compared in constant time.
- **Nothing sensitive in logs.** Questions and answers are not logged, and request logging is off.
- **Careful with input.** API input is validated; errors from Ollama or Qdrant return `503` with a short hint, without internals.
- **The container runs as a non-root user**, and the image contains no data, keys or tests.
- **No legal texts or derived data in the repository.** Everyone gets the texts from EUR-Lex; `data/` is ignored by git.
- **Tests never use the network.** Any real network access in a test fails it.
- **Use only invented examples** when trying the tool, especially with a cloud model.

## Known limits

- The citation check confirms that cited sources exist, not that they support the statement.
- Long paragraphs are split at point boundaries, so a piece may start with a sub-point such as `(i)` without the point above it. Footnote markers such as `(12)` stay in the text. Recitals are not used yet.
- 20 test questions are enough to see patterns, not to rank close results.
- Qdrant runs without authentication, and the Docker images are not pinned to digests yet.
- One-shot answers from a 3B model miss exceptions and conditions (see Article 6(3) above).

## What's next

1. **The agent** (LangGraph): the model fills in a fixed form about the use case, the code applies the rules (Article 5, then Annex III, then the Article 6(3) exception and the profiling rule, then GDPR), targeted searches supply the citations, missing facts become follow-up questions, and nothing is final without human approval. Measured on about 10 invented use cases with known answers.
2. **Cloud as an option:** Azure OpenAI as a second model, compared with the local one on the same tests; Azure AI Search as a second search backend.
3. **.NET integration:** a small C# client (Semantic Kernel) that calls the API.
4. **Trust:** a per-sentence faithfulness check, 40 test questions, pinned images, authentication for Qdrant.
5. **Later:** serving the model with vLLM on a rented GPU, measured against Ollama.

## Sources and licences

- **Legal texts:** © European Union, [EUR-Lex](https://eur-lex.europa.eu/). Regulation (EU) 2024/1689 (AI Act) and Regulation (EU) 2016/679 (GDPR). Reuse is authorised provided the source is acknowledged, under Commission Decision 2011/833/EU. Only the Official Journal of the European Union is authentic. The texts are not redistributed here.
- **Model:** Llama 3.2 3B is used under the Llama 3.2 Community License and Acceptable Use Policy. The policy's restriction for people and companies in the EU applies to the multimodal (vision) models, not to the 1B and 3B text models.
- **Code:** MIT, see [LICENSE](LICENSE).
