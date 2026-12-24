# ai-act-gdpr-check

Checks an AI idea against the **EU AI Act** and the **GDPR**, shows the exact article and lets a person make the final call. You can also just ask a question and get an answer drawn only from the official texts, with its sources. It runs entirely on a laptop. Under the hood: cited RAG and a LangGraph agent that asks when facts are missing and drafts a report for a human reviewer.

*One of three projects with one idea: AI does the work, code sets the limits, a person decides, and I measure whether it works. [1. Make it useful (upfitter-visualizer)](https://github.com/Aix-la-Chapelle/upfitter-visualizer) · [2. Make it safe (flux-mcp)](https://github.com/Aix-la-Chapelle/flux-mcp) · **3. Make it allowed (ai-act-gdpr-check)***

> **Not legal advice.** Everything this tool produces is a draft for a reviewer, for example from legal, data protection or IT security. Only the texts published in the Official Journal of the European Union are authentic. See the [Disclaimer](#disclaimer).

## Results at a glance

**In one sentence:** an AI assistant that checks AI use cases against the EU AI Act and GDPR, where the AI only makes suggestions, code verifies every fact, and a person makes the final call, with every claim below measured on a test set.

| Question | Answer (measured) |
|---|---|
| Does search find the right legal article? | Yes for 14 of 20 test questions: the right article was among the top 4 results. I compared 5 embedding models and 4 search strategies and kept the best (hybrid search). |
| Can a small AI model judge the risk on its own? | No. A small model (3B) running on a laptop, without any checks, got 5 of 10 risk classes right. |
| What fixed it? | Code that checks every quote against the case description, cross-checks with search, and one targeted question to a human reviewer: **10 of 10** correct, with fewer questions to the reviewer than checking every fact by hand. |
| And a stronger cloud model? | `gpt-4.1-mini` on Azure OpenAI (EU region): 10 of 10, asking the reviewer 2.7 questions per case on average and taking about 1 second to read a case description. The whole test cost about 2 cents. |
| And NVIDIA's hosted models? | Nemotron with reasoning on: 10 of 10, but close to a minute or more per description. Lightning with reasoning off: 2.5 s per description; it got one case wrong on its own, and the grounded form's code checks brought it back to **10 of 10** at 16 s. |
| Does each cited source back up its sentence? | A check per sentence, new in 0.9.0. On 38 hand-labelled statements about the AI Act it caught all 7 changed dates and amounts, all 8 wrong source numbers and 4 of 7 claims the source does not make, without a false alarm on the 16 correct ones. It misses a sentence that contradicts its source in the source's own words. |
| Can I train and ship my own model too? | Yes: a PyTorch classifier, tracked in MLflow and exported to ONNX, finds the right chapter of the law 47% of the time (against 19% by guessing), with identical answers after export (see [A small PyTorch model](#a-small-pytorch-model-mlflow-and-onnx)). |
| Is it private and secure? | Runs locally by default, no telemetry, no secrets in the repo, non-root container, 146 automated tests without network access, CI on every push. |

The model results above were measured with version 0.7.0: the first 10 test cases and the AI Act as published in 2024. Version 0.8.0 adds the 2026 amendments and two cases; for these, the rules were checked with the correct facts (12 of 12) and by automated tests, but the model runs were not repeated.

## Why I built this

Before writing any code, I asked a small local model: *"In two sentences: what is the EU AI Act?"* It answered that the AI Act is *"a proposed regulation"*. It is not: it was adopted as Regulation (EU) 2024/1689 and has applied since 1 August 2024. The model answered from old training data and could not say where its answer came from.

That is the core problem of generative AI in a company. When a department wants to use an AI tool ("HR wants an AI to pre-screen job applications"), someone has to check it against the AI Act and the GDPR. That check needs the current text and exact references, not a confident summary from memory.

This project is my answer to that problem, built the way I would build it for production: grounded in the source, cited, guarded by code, measured on labelled cases, secure by default, and honest about what it cannot do yet.

## Design principles

1. **The model suggests, code decides, people approve.** The legal steps are tested code; the model only reads text and proposes facts; a reviewer signs off every report.
2. **Nothing without a source.** Answers come only from retrieved articles and must cite them; facts must quote the description; if nothing relevant is found, the model is not asked at all.
3. **People where they matter.** A person answers what is unknown and confirms the few answers that decide a result on their own, rather than checking everything.
4. **Measure before claiming.** Every design choice below was made on labelled data, and every number in this README was measured, including the failures.
5. **Secure and private by default.** Local services, no telemetry, no data in logs, no secrets or legal texts in the repository.

## Where it stands (version 0.9.0)

- Both regulations, taken from EUR-Lex and split into 1,145 citable pieces, one per article paragraph or annex point. The parser checks itself against the known structure of each law.
- Hybrid search (meaning plus keywords) in a local Qdrant database, chosen by comparing five open embedding models and four search strategies on 20 test questions.
- Cited answers from a local model (Ollama), with a citation check and a strict refusal rule, from the command line or an HTTP API (FastAPI) in Docker.
- **A support check per sentence:** every date, amount and Article reference must appear in the cited source, and a source that was given but not cited must not fit the sentence clearly better. Flags go to the reviewer (see [Does each source support its sentence?](#does-each-source-support-its-sentence)).
- An agent (LangGraph) that checks an AI use case step by step: prohibited practices, the high-risk list, the exception and its profiling rule, transparency, GDPR. It ends with a cited draft report that a reviewer approves or rejects.
- The same answers and agent on **Azure OpenAI** as an opt-in alternative to the local model (`AICHECK_LLM=azure`), measured on the same tests.
- **Telemetry without content:** every model call can be recorded with model, duration, tokens and outcome, never the question or answer, and sent as OpenTelemetry spans (for example to Azure Monitor).
- **Three model backends, one benchmark:** the local model, Azure OpenAI and NVIDIA's hosted models are interchangeable behind one interface and measured on the same cases (see [The agent on NVIDIA's hosted models](#the-agent-on-nvidias-hosted-models)).
- **A side experiment with the full model lifecycle:** a small PyTorch classifier that tells which chapter of either law a passage comes from, trained on the CPU, tracked and registered with MLflow, and exported to ONNX (see [A small PyTorch model](#a-small-pytorch-model-mlflow-and-onnx)).

- **The AI Act as amended in 2026:** the agent works on the EUR-Lex consolidated text that includes Regulation (EU) 2026/1744 (the Digital Omnibus on AI). It checks the two new prohibited practices for systems that generate content and states the new date from which the high-risk rules apply.

**Next:** the agent in the API, and a C# client (Semantic Kernel). See [What's next](#whats-next).

## What I learned

- **Finding the right article is not the hard part; ranking it is.** The correct article is among the top 20 results for 18 or 19 of 20 questions, but among the top 4 (what the model actually sees) for at most 14. Many legal articles sound alike: asked about the obligations of companies that *use* a high-risk system, vector search returned Article 25 instead of Article 26.
- **Meaning and keywords fail on different questions, so I use both.** Vector search found the start date of the AI Act; keyword search missed it. Keyword search found the definition of an "AI system"; vector search missed it. Combined: 14 of 20, against 13 for vectors and 11 for keywords alone. A larger embedding model did not do better.
- **On a laptop CPU, reading the sources costs more time than writing the answer.** One question: 905 prompt tokens read in 23.6 s, a 53-token answer written in 6.2 s. So the pieces are kept short (at most 1,500 characters) and only the best 4 go to the model.
- **A citation check catches invented sources, not wrong attribution.** In a real API answer, the model stated facts from sources [2] and [3] but cited only [1]. The check passed. That is why I call it a *citation* check, not verification. Version 0.9.0 adds a second check for exactly this case: it compares each sentence with every source it was given, so a sentence that fits [2] but cites [1] is flagged.
- **A small model answering in one go stops at the first fitting source.** Asked whether CV-screening software is high-risk, it cited Annex III, point 4, but ignored the Article 6(3) exception and its profiling rule in the same sources. That is why the legal steps are code.
- **A small model cannot even be trusted to fill in a form.** Told to answer "unknown" when the description does not say, it still filled in 19 facts wrongly across 10 cases. A wrong fact is worse than an empty one: it skips the question that would have caught it. Having a person confirm every fact fixed the result but cost 11 questions and 17 corrections per run. Requiring evidence quotes checked by code fixed most of it instead, and one targeted question closed the rest (see [The agent](#the-agent)).
- **Checking that a quote exists is not checking that it supports the answer.** The last miss came from real quotes about the wrong thing. The fix was not more checking everywhere, but a person on the one kind of answer that decides a result alone.
- **How much checking a model needs depends on the model, so measure it per model.** The small local model needed grounding and a targeted human check to reach 10 of 10. `gpt-4.1-mini` on Azure reached 10 of 10 with the plain form and only 2.7 questions per case; grounding then added questions (5.5 per case) without adding accuracy on these cases. The design stays the same either way: the rules decide, the decisive answers go to a person, and the evaluation shows how much checking each model needs.
- **Turn off what the task does not need, and let code catch the rest.** NVIDIA's Lightning model with reasoning on was right every time but took 98 s per description; with reasoning off it took 2.5 s and made one wrong call, which the grounded form's quote checks caught. Measure accuracy, questions and time together; any one alone misleads.
- **A fair split matters more than the model.** Paragraphs of one article sound alike, so the chapter classifier is tested on articles it never saw in training, not on random paragraphs. Its mistakes are understandable ones: GDPR Chapter VII (cooperation) taken for Chapter VI (supervisory authorities), both about the same authorities.
- **A tool about current law has to follow the law as it changes.** The AI Act was amended in 2026 by Regulation (EU) 2026/1744 (the Digital Omnibus on AI). It added two prohibited practices and moved the date from which the high-risk rules apply. Version 0.8.0 switched to the consolidated text, which brings new article numbers such as 4a and 75a, new paragraphs such as 5(1a) and change markers in the page. Because the parser checks every structure it finds against the expected count, the change surfaced as a clear parse error, not as quietly missing law. Every report still states which text it is based on.

## How it works

**Once, to set up**

1. **Get the texts** (`fetch.py`, `sources.py`). EUR-Lex usually blocks scripts, so the reliable way is to copy or save the page from a browser. Downloads are accepted only from `europa.eu`, a bot-check page is never saved, and the SHA-256 and date of each text are recorded.
2. **Split them into citable pieces** (`parse.py`). Article headings are accepted only in their expected order, so a quoted "Article 1" inside an amendment is not mistaken for a real one. Signatures, footnotes and page footers are dropped. The parse must find exactly 119 articles and 14 annexes in the AI Act (the consolidated text, including articles added later such as 4a and 75a) and 99 articles in the GDPR, or it writes nothing. The change markers of the consolidated text (such as ▼M1) are dropped, and one deleted paragraph number is tolerated.
3. **Index each piece twice** (`embed.py`, `bm25.py`, `store.py`): as a vector, from an open Hugging Face model (default `snowflake/snowflake-arctic-embed-s`), and as BM25 keywords. Both go into Qdrant, running locally.

**For every question**

4. **Hybrid search** (`store.py`, `retrieve.py`). Both searches run, and Qdrant merges them with reciprocal rank fusion, which uses rank positions rather than raw scores, because the two scores are on different scales. The best 4 pieces go on.
5. **Answer** (`answer.py`). The local model (`llama3.2:3b` in Ollama) gets the numbered sources and strict rules: use only these, cite them as [1], [2], and if they do not answer the question, reply exactly `NO SOURCE FOUND`. Temperature 0, so the same question gives the same answer.
6. **Check** (`answer.py`). If the answer cites nothing, or cites a source it was not given, the citation check fails. Only the exact refusal counts as a refusal.
7. **Check each sentence against its sources** (`faithfulness.py`). Code compares the dates, amounts, numbers and Article references of every sentence with the sources it cites. A scorer then rates how well each of the given sources fits the sentence: by default the share of the sentence's words found in a source (no model needed), optionally a small cross-encoder (`AICHECK_SUPPORT_SCORER=minilm-l6`). A sentence is flagged when a figure is missing, when an uncited source fits clearly better, or when even the best cited source fits poorly.

**Measuring** (`evaluate.py`, [`eval/retrieval_questions.json`](eval/retrieval_questions.json)): 20 questions worded as a business user would ask them, each with the article a correct search must return. I checked every expected answer against the parsed texts before using it.

**For a use case: the agent** (`agent.py`, `facts.py`, `rules.py`), a LangGraph workflow:

7. **Suggest, with evidence** (`grounding.py`). The local model fills in a fixed form about the use case (role, area, the prohibited practices, profiling, transparency, personal data) using Ollama's structured output, and quotes the phrase from the description behind each value. Code then keeps only what holds up: the quote must appear in the description word for word; a "no" needs a negative quote ("does not…", "no data…"), because a wrong "no" skips a check; "area: none" is never taken from the model; and the model's area must match a search of the eight Annex III points. Everything else stays "unknown".
8. **Ask.** The workflow pauses for a person. It always asks what is unknown and any "yes" to a prohibited practice; by default (`aicheck assess`) it also shows every other suggested fact to confirm with Enter or correct. Suggestions come with the model's quote and the Annex III search result. A new answer can open a new question (no profiling → is it only a narrow procedural task?). The report records for each fact whether the model suggested it and the person confirmed or corrected it, or the person supplied it.
9. **Apply the rules.** Code, not the model, decides in a fixed order: Article 5 (prohibited), Article 6(2) and Annex III (high-risk), the Article 6(3) exception and its profiling rule, Article 50 (transparency), then obligations (Articles 4, 16, 26) and GDPR (Articles 6, 9, 22, 35). Unknown facts that matter make the result "undetermined", never "minimal".
10. **Cite exactly.** Each finding points to the chunk it rests on, fetched by its id rather than searched, and narrowed to the point or sentence: Article 5(1)(f) for emotion recognition at work, the last sentence of Article 6(3) for profiling. A source missing from the index is flagged, not hidden.
11. **Review.** The workflow pauses again with the draft. A reviewer approves or rejects it with a note; the report is saved with its facts, who supplied each fact (description or person), the citations and the decision.

[`eval/use_cases.json`](eval/use_cases.json) holds 12 invented use cases (three prohibited, three high-risk, one exception, three with transparency obligations, two minimal; the last two cases, added with version 0.8.0, test the prohibition added in 2026 and its counterpart, a general image generator with filters), each with every fact a careful reviewer would establish and the expected class.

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
| `POST /ask` | Same input → answer, citation check result, the support check per sentence, the sources and timings, plus the notice that it is a draft for human review |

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

**Measure the support check:**

```bash
aicheck support-eval --scorer coverage,minilm-l6
```

It needs only the parsed texts (`aicheck parse`), not Qdrant or a model service. For each scorer it prints how many wrong statements were caught, how many correct ones were flagged, and a sweep of other thresholds.

**6. Check a use case with the agent** (use invented or anonymised descriptions):

```bash
aicheck assess "HR wants to buy a tool that scores and ranks applicants; recruiters make the final decision."
```

It reads the description, shows the model's suggestions for you to confirm (Enter) or correct, asks about what it does not know (`y`, `n`, or Enter for unknown), shows the draft and asks you to approve or reject it. The report and its data are saved in `out/assessments/` (ignored by git).

**7. Measure the agent:**

```bash
aicheck assess-eval
```

It checks the rules alone with the correct facts, then runs the agent in three modes: the plain form trusted, the grounded form trusted, and the grounded form with every fact confirmed. For each it reports correct risk classes, questions and corrections per case. The person's answers come from each case's correct facts.

**8. Optional: use Azure OpenAI instead of the local model.** Create an Azure OpenAI resource in an EU region, deploy a small model with deployment type *Standard* (processing stays in that region), put the key in a file that only you can read, and add three lines to `.env`:

```bash
chmod 600 ~/.config/ai-act-gdpr-check/azure-openai.key
# .env
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com
AZURE_OPENAI_DEPLOYMENT=<your-deployment>
AZURE_OPENAI_API_KEY_FILE=~/.config/ai-act-gdpr-check/azure-openai.key
```

```bash
AICHECK_LLM=azure aicheck ask "Is CV screening high-risk?"
AICHECK_LLM=azure AICHECK_METRICS_FILE=out/metrics.jsonl aicheck assess-eval
aicheck metrics --file out/metrics.jsonl
```

**9. Optional: use a model hosted by NVIDIA.** Create a free account and API key at build.nvidia.com (the free tier is for prototyping and testing), put the key in a file that only you can read, and name the model as it appears in NVIDIA's catalog:

```bash
chmod 600 ~/.secrets/nvidia_api_key
# .env
NVIDIA_MODEL=<model name from build.nvidia.com, e.g. nvidia/...>
NVIDIA_API_KEY_FILE=~/.secrets/nvidia_api_key
```

```bash
AICHECK_LLM=nvidia AICHECK_METRICS_FILE=out/metrics.jsonl aicheck assess-eval
# reasoning models: compare with their reasoning phase switched off
AICHECK_LLM=nvidia NVIDIA_THINKING=off AICHECK_METRICS_FILE=out/metrics.jsonl aicheck assess-eval
```

NVIDIA does not state where hosted requests are processed, so send only invented descriptions, such as the test cases.

`aicheck metrics` summarises every recorded call: count, failures, average and slowest time, tokens, refusals and failed citation checks per model. Only numbers are recorded. Use invented descriptions only with a cloud model.

## The evidence

Measured on 16 and 17 December 2026 on a laptop: a 4th-generation Intel Core CPU, 16 GB RAM, no usable GPU.

### Parsing

| Text | Articles | Annexes | Pieces | Longest piece |
|---|---|---|---|---|
| AI Act (consolidated text of 27 July 2026) | 119 of 119 | 14 of 14 | 732 | 1,496 characters |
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

**Measured again on the amended AI Act (version 0.8.0, 24 December 2026).** With the consolidated text (732 AI Act pieces instead of 665), `arctic-s` with `hybrid` still finds the right article in the top 4 for 14 of 20 questions (hit@1 0.30, hit@20 0.85, MRR 0.45). Dense search stays at 0.65. Keyword search drops from 0.55 to 0.50, and the reranker from 0.70 to 0.60. Some new pieces now compete with the expected ones: for the definition of an "AI system", the top results include the new Annex XIV and the new Article 6(1a) to (1c). The default stays `arctic-s` with `hybrid`.

One question is missed by every combination: *"Does a customer service chatbot have to tell people that they are talking to a machine?"* The article says people must be *"informed that they are interacting with an AI system"*; neither the words nor, apparently, the meaning are close enough.

With 20 questions, one question is 0.05, so small differences are noise. Growing the set to 40 is next.

### Answers

**First answer**, in the CLI, with vector search: *"Is software that filters job applications high-risk?"* The model said yes, because of Annex III, point 4(a) (recruitment or selection), and cited only that source. Correct, in 36.7 s in total. It ignored Article 6(3), which was among its sources (see [What I learned](#what-i-learned)).

**Same question through the API**, with hybrid search: Annex III, point 4 came back as source [1], and the answer was correct. But its second sentence, about informing workers' representatives and giving information to deployers, comes from sources [2] (Article 26(7)) and [3] (Article 13), while the model cited only [1]. The citation check passed. Correct content, wrong attribution: the clearest example of what the check does not catch.

**The API in Docker:** the image builds in about 1 minute; `/health` reported Qdrant, the index (1,078 pieces) and Ollama ready; port 8000 listened on `127.0.0.1` only.

### Does each source support its sentence?

The citation check above only confirms that an answer cites sources it was given. The support check (`faithfulness.py`, version 0.9.0) goes one step further, sentence by sentence. To measure it, I wrote 38 answer sentences about real passages of the amended AI Act ([`eval/faithfulness_cases.json`](eval/faithfulness_cases.json)), each citing one of four given sources: 16 correct, 7 with a changed date, amount or Article reference, 8 citing the wrong source number, and 7 making a claim the source does not make. Measured on 24 December 2026 on the laptop:

| Check | False alarms on correct sentences | Changed figures caught | Wrong source caught | Claims not in the source caught | Time per sentence |
|---|---|---|---|---|---|
| Figures only (code) | 0 of 16 | 6 of 7 | 2 of 8 | 0 of 7 | under 1 ms |
| **Figures + word coverage (default)** | **0 of 16** | **7 of 7** | **8 of 8** | **4 of 7** | 17 ms |
| Figures + cross-encoder `minilm-l6` | 0 of 16 | 7 of 7 | 8 of 8 | 1 of 7 | 285 ms |

**What the numbers mean.** Comparing figures exactly is cheap and catches the most expensive mistake in a legal draft, a wrong date or fine, without any model. The one changed figure it missed is instructive: *"the new prohibition on intimate deepfakes applies from 2 February 2025"* cites Article 113, which does contain that date, for other chapters; the actual date for the new prohibition is 2 December 2026. Word coverage flagged it anyway, because the cited source says little about deepfakes. Comparing a sentence with all four sources catches a wrong source number reliably: the right source simply fits better.

**What it misses.** The three claims that passed all reuse the source's own words: that providers must *guarantee* a level of AI literacy (the source says they need not), that the Article 6(3) exception covers profiling (the source says profiling is always high-risk), and that logs must be sent to the authority every month (an added duty). Counting shared words cannot see a contradiction. A natural language inference model, which judges whether one text follows from another, is the next thing to try, and a person stays the final check.

**Caveats.** I wrote the correct sentences close to the wording of the law, which flatters word coverage, and I chose the thresholds on the same 38 sentences. Model-written answers paraphrase more, so expect more false alarms. The cross-encoder (`minilm-l6`) did no better: with its default thresholds it caught only 1 of the 7 claims, and the best thresholds in the sweep (a minimum score of 4.6) reached the same 19 of 22 as word coverage, while taking about 17 times as long. It was trained to rank web search results, not to judge whether a text supports a claim, so word coverage stays the default.

### The agent

10 invented use cases (c01 to c10), `llama3.2:3b` on the laptop CPU, 17 December 2026, with version 0.4 and the AI Act as published in 2024. With the 2026 amendments in version 0.8.0, the rules get all 12 risk classes right given the correct facts; the model runs below were not repeated on the 12 cases.

Given the correct facts, the rules get all 10 risk classes right. Every wrong result below therefore came from a fact the model filled in wrongly, not from the rules. With the plain form, the 19 wrong facts were the area (6 times), whether people interact with the system (6), automated decisions (3), special categories of data (3) and generated content (1). Same cases, same model, five ways to handle it:

| Mode | Right | Questions per case | Wrong facts used without asking | Corrections by the person |
|---|---|---|---|---|
| Plain form, trusted | 5 of 10 | 7.0 | 19 | none (wrong facts are never asked) |
| Plain form, every fact confirmed | 10 of 10 | 11.1 | 0 | 17 |
| Grounded form, trusted | 9 of 10 | 9.5 | 6 | none |
| Grounded form, every fact confirmed | 10 of 10 | 11.1 | 0 | 6 |
| **Grounded form, trusted, prohibited "yes" confirmed (0.4.1)** | **10 of 10** | **9.9** | **4 (none changed a result)** | **2** |

Grounding cut the wrong facts from 19 to 6 and took trusted mode from 5 to 9 of 10. The cost is time: the model writes a quote for every fact, so reading one description takes about 46 s instead of 10 s on the laptop CPU.

The one miss is the instructive part. For the loan model (c05), the model said "yes" to two prohibited practices and backed both with quotes that really are in the description, just not about those practices. The asymmetry rule only guarded "no" answers, so the high-risk system came out as prohibited. Checking that a quote exists is not the same as checking that it supports the answer. Version 0.4.1 therefore always asks a person about a "yes" to a prohibited practice: such a "yes" decides the whole result on its own and is rare, so one targeted question is cheap. The other facts stay trusted. Measured again: 10 of 10, with 9.9 questions per case and 2 corrections, compared with 11.1 questions and 6 corrections when a person confirms everything.

### The agent on Azure OpenAI

The same 10 cases and modes with `gpt-4.1-mini` (version 2025-04-14) on Azure OpenAI, Standard deployment in Sweden Central, measured on 20 December 2026:

| Mode | Right | Questions per case | Wrong facts used without asking | Corrections by the person | Reading one description |
|---|---|---|---|---|---|
| Plain form, trusted | 10 of 10 | 2.7 | 2 (none changed a result) | 2 | 1.2 s |
| Grounded form, trusted | 10 of 10 | 5.5 | 3 (none changed a result) | 2 | 3.3 s |
| Grounded form, every fact confirmed | 10 of 10 | 11.1 | 0 | 2 | 3.3 s |

Both corrections were the same kind as the local model's last miss: a "yes" to a prohibited practice (social scoring) for a system that does not do it. The rule from 0.4.1 sent both to a person, so neither reached a result. The whole evaluation used about 18,500 input and 4,700 output tokens, roughly 2 US cents at Azure's list price.

So with a stronger model, the grounded form mainly costs questions and time here. It still records the quote behind every fact, which a reviewer can use, but on these 10 cases the plain form plus the targeted check on decisive answers was enough.

### The agent on NVIDIA's hosted models

The same 10 cases on two Nemotron models from NVIDIA's free prototyping tier (`AICHECK_LLM=nvidia`): the large `nemotron-3.5-super-vl-120b-a12b` and the small, fast `nemotron-3.5-lightning-30b-a3b`, the second with its reasoning phase on (its default) and off (`NVIDIA_THINKING=off`).

| Model | Mode | Right | Questions per case | Wrong facts used without asking | Reading one description |
|---|---|---|---|---|---|
| Super (reasoning) | Plain form, trusted | 10 of 10 | 10.5 | 1 | 52.7 s |
| Super (reasoning) | Grounded form, trusted | 10 of 10 | 10.9 | 0 | 58.0 s |
| Lightning, reasoning on | Plain form, trusted | 10 of 10 | 10.2 | 2 | 98.5 s |
| Lightning, reasoning off | Plain form, trusted | 9 of 10 | 8.9 | 3 | **2.5 s** |
| Lightning, reasoning off | Grounded form, trusted | **10 of 10** | 9.9 | 1 | 16.2 s |
| Lightning, reasoning off | Grounded form, every fact confirmed | 10 of 10 | 11.1 | 0 | 16.2 s |

With reasoning on, both models were right every time but slow: close to a minute or more per description and thousands of reasoning tokens. Lightning's grounded run with reasoning on did not finish; the connection closed after almost six minutes on one description. With reasoning off, Lightning read a description in 2.5 seconds, about 40 times faster, but filled in three facts wrongly; one of them (the narrow-task exception of Article 6(3)) changed the result of c10. The grounded form, which asks for a quote behind every fact, caught it and brought the model back to 10 of 10 at 16 seconds per description.

So the same pattern as with the local model holds: a fast model plus code checks did what slow reasoning did, at a fraction of the time. All NVIDIA models stayed cautious and left most facts to the reviewer (about 9 to 11 questions per case, against 2.7 for `gpt-4.1-mini`), which is safe for compliance work but saves less reviewer time. The prompts were written for other models; NVIDIA's Nemotron 3.5 Decision, built for exactly these bounded decisions, is the next thing to measure once its hosted endpoint is available again.

### Pilot KPIs

**If a company tried this assistant for real, how would we know it is worth it?** A pilot means a real team, for example a compliance department, using the tool for a few weeks. These are the numbers such a pilot should report. Some I could measure myself; the most important ones need real reviewers, so I do not claim them yet.

| What we want to know | How to measure it | What I have measured so far |
|---|---|---|
| How fast does it produce a first draft? | Time from question to a cited answer | 36.7 s for one cited answer on a laptop CPU |
| Does search find the right article? | How often the right article is among the 4 sources the model sees | 14 of 20 test questions |
| Is the final risk class right? | Share of the 10 test cases classified correctly | Up to 10 of 10 with every model tested: the small local model needs the code checks to get there (5 of 10 without them); `gpt-4.1-mini` on Azure and NVIDIA's Nemotron reach it as well |
| Does it save the reviewer time? | Minutes a reviewer needs per assessment, with and without the draft, on the same cases | Not yet: this needs real reviewers |
| Do reviewers accept the drafts? | Share of drafts accepted without major changes | Not yet: this needs real reviewers |
| Does every citation really support its claim? | Share of answers whose cited source does not back up what is said | On 38 hand-written statements: 19 of 22 wrong ones flagged, no false alarms. Not yet measured on answers the model wrote itself |

The last three rows are what a business would decide on. Until they are measured, the honest claim is that the assistant is accurate on a small test set, not that it saves time.

### A small PyTorch model, MLflow and ONNX

**Why I built it.** Everything else in this project uses pretrained models: embedding models for search and language models for answers. That covers only half of the lifecycle. This experiment covers the other half, end to end and on my own labels: train a model in PyTorch, track the runs with MLflow, register the result, export it to ONNX, and prove that the exported model gives the same answers. It is a side experiment; the assistant does not use it.

**What it does.** Give it a passage of the AI Act or the GDPR, and it tells you which chapter the passage comes from: for example "AI Act, Chapter III (high-risk AI systems)" or "GDPR, Chapter V (transfers outside the EU)". That makes 25 possible answers: the chapters of both laws, plus the AI Act annexes as one. I chose this task because the data already contains the right answer for every passage, so I did not have to label anything by hand.

**How the model works.** It is deliberately simple, so that it trains in seconds on a laptop CPU and every step can be explained. The passage is split into word stems (the same ones keyword search uses), each stem gets a learned list of 64 numbers, those lists are averaged into one, and a single layer turns that average into a score for each of the 25 chapters. Training takes 14 to 26 seconds, depending on the machine.

**How I kept the test honest.** The easy mistake would be to split paragraphs at random. Paragraphs of one article sound very similar, so the model would see paragraph 1 of an article in training and paragraph 2 in the test, and look better than it is. Instead, whole articles go to one side or the other: 864 passages to learn from, and 214 passages from 53 articles and annexes the model has never seen. A fixed random seed makes every run give the same numbers; I checked this on two machines.

**What came out:**

| Measured on the 214 unseen passages | Result |
|---|---|
| Right chapter (out of 25) | **47 %**, against 19 % for always guessing the most common chapter |
| Right law (AI Act or GDPR) | 90 % |
| Macro F1 (every chapter counts equally) | 0.37, against 0.02 |
| ONNX Runtime against PyTorch | the same answer for 214 of 214 passages |
| Time per passage, model call only | ONNX Runtime 1.2 to 2 times faster (laptop: 0.06 ms against 0.12 ms) |

**What the numbers mean.** The model clearly learns something real: it finds the right chapter 2.5 times as often as guessing, and the right law 9 times out of 10. Its mistakes make sense, too. It often mixes up GDPR Chapter VI (supervisory authorities) and Chapter VII (how those authorities cooperate), because both talk about the same authorities in the same words. A model that only counts words cannot tell them apart; that would need a model that understands context, such as a transformer, and a GPU to train it.

**What MLflow and ONNX add.** MLflow records every run: the settings, the training loss after each round and the test results. The final model is registered as `chapter-classifier`, so there is always a clear answer to "which model is this, and how good was it?". Everything stays in a local database, with telemetry switched off. The ONNX export turns the model into a single file that runs without PyTorch. It was faster here, but at well under a millisecond either way speed hardly matters. What matters is that the exported file was checked against the original on every test passage before I trusted it.

```bash
pip install -e ".[ml]"                  # PyTorch, MLflow, ONNX Runtime (CPU is enough)
python -m ai_act_gdpr_check.chapter_model --data data
mlflow ui --backend-store-uri sqlite:///out/mlflow.db   # optional: browse the runs locally
```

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
- **Cloud is opt-in and kept narrow.** Azure OpenAI is used only with `AICHECK_LLM=azure`; the endpoint must be `https`; the key is read from a `chmod 600` file (never from `.env` or a variable) and never appears in errors or logs. The measured deployment is in an EU region with deployment type *Standard*, so processing stays in that region. NVIDIA's hosted models follow the same rules (`AICHECK_LLM=nvidia`, fixed `https` endpoint, key from a `chmod 600` file); since NVIDIA does not state where requests are processed, they are for invented test cases only.
- **Telemetry without content.** Recorded metrics and OpenTelemetry spans contain model, timing, token counts and outcomes only, never questions, answers or descriptions.
- **Use only invented examples** when trying the tool, especially with a cloud model.

## Known limits

- The support check flags, it does not prove. It misses a sentence that contradicts its source in the source's own words (3 of 7 such claims passed), and its thresholds were chosen on the same 38 statements it was measured on, which I wrote myself, close to the wording of the law. Answers that a model paraphrases more freely will score lower, so false alarms are likely to rise.
- Long paragraphs are split at point boundaries, so a piece may start with a sub-point such as `(i)` without the point above it. Footnote markers such as `(12)` stay in the text. Recitals are not used yet.
- 20 test questions are enough to see patterns, not to rank close results.
- Qdrant runs without authentication, and the Docker images are not pinned to digests yet.
- One-shot answers from a 3B model miss exceptions and conditions (see Article 6(3) above).
- **The AI Act text is the EUR-Lex consolidated text of 27 July 2026.** Consolidated texts are documentation only and have no legal effect; only the Official Journal is authentic. Later amendments need a new consolidated version and a re-index. The agent states one application date (high-risk rules for Annex III systems from 2 December 2027), not every date in Article 113.
- The agent asks about four of the prohibited practices in Article 5(1), plus the two added in 2026 for systems that generate content, not all of them, and does not check AI in regulated products (Annex I, Article 6(1)) or general-purpose AI models. Every report lists this.
- Grounding checks that a quote exists and, for a "no", that it is negative, not that it is about the right fact. A person now confirms every prohibited "yes", but 4 wrong facts were still used without asking in the evaluation (none changed a result).
- 12 use cases show the pattern, not a reliable rate; the set needs to grow. On these cases `gpt-4.1-mini` made no mistake that changed a result, which says more about the size of the set than about the model.
- `gpt-4.1-mini` version 2025-04-14 is marked *Legacy* by Azure and retires in April 2027; the comparison has to be repeated with its successor.
- The HTTP API still uses the local model only; Azure OpenAI is available from the command line.
- The agent keeps paused assessments in memory: they are lost if the process stops. A persistent checkpointer is the step before it goes into the API.
- The chapter classifier is a learning experiment, not used by the assistant. One split and one model size; no tuning was done, because there is no separate validation set yet.

## What's next

1. **The agent in the API:** start, answer and review endpoints, with a persistent checkpointer so paused assessments survive a restart.
2. **More of Azure:** Azure OpenAI in the HTTP API, Azure AI Search as a second search backend, and the Azure setup as infrastructure as code (Bicep).
3. **.NET integration:** a small C# client (Semantic Kernel) that calls the API.
4. **Trust:** measure the support check on answers the models wrote themselves, a check for contradictions (a natural language inference model), 40 test cases, pinned images, authentication for Qdrant.
5. **Later:** serving the model with vLLM on a rented GPU, measured against Ollama.

## Disclaimer

**A personal project.** I built it in my own time, with my own equipment and accounts, as a learning and portfolio project. It is not connected to any employer, client or customer, and it contains no data, code or information from any of them.

**Not legal advice.** The results are drafts for a qualified person, for example from legal, data protection or IT security, and they can be incomplete or wrong. Do not rely on them without such a review. Only the texts published in the Official Journal of the European Union are authentic, and the law and its guidance can change after the version this tool has downloaded.

**What the numbers mean.** All measurements come from small test sets that I wrote myself: 20 questions, 12 invented use cases and 38 statements written for the support check. They show how the approach behaves on those cases, not how any model or product performs in general. Results can differ with other cases, prompts, settings, model versions or hardware, and hosted models change over time.

**Cloud models.** Azure OpenAI and NVIDIA's hosted models were used only with invented descriptions, under each provider's own terms; NVIDIA's free tier is for prototyping and testing. Do not send personal, confidential or customer data to a cloud model through this tool.

**No affiliation.** Not affiliated with, sponsored or endorsed by the European Union, Microsoft, NVIDIA, Anthropic, Meta, Ollama, Qdrant or any other organisation or product named here. Names and trademarks belong to their owners and are used only to describe what was tested.

**No warranty.** The software is provided as is, under the MIT licence, without warranty of any kind. Use it at your own risk.

## Sources and licences

- **Legal texts:** © European Union, [EUR-Lex](https://eur-lex.europa.eu/). Regulation (EU) 2024/1689 (AI Act) and Regulation (EU) 2016/679 (GDPR). Reuse is authorised provided the source is acknowledged, under Commission Decision 2011/833/EU. The AI Act is used in the EUR-Lex consolidated version of 27 July 2026 (CELEX 02024R1689-20260727), which includes the amendments by Regulation (EU) 2026/1744; consolidated versions are documentation only and have no legal effect. Only the Official Journal of the European Union is authentic. The texts are not redistributed here.
- **Model:** Llama 3.2 3B is used under the Llama 3.2 Community License and Acceptable Use Policy. The policy's restriction for people and companies in the EU applies to the multimodal (vision) models, not to the 1B and 3B text models.
- **Embedding and reranking models:** downloaded from Hugging Face when first used, each under its own licence shown on its model page. They are not redistributed here.
- **Azure OpenAI:** optional; used through my own Azure subscription under Microsoft's product terms. Only invented descriptions were sent.
- **NVIDIA hosted models:** optional; the Nemotron models were called through NVIDIA's API catalog (build.nvidia.com) under the NVIDIA Developer Program, whose free tier is for prototyping and testing, and under the terms shown on each model's page. Only invented descriptions were sent. No model weights are redistributed here.
- **Code:** MIT, see [LICENSE](LICENSE).
