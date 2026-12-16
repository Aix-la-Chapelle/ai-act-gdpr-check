# ai-act-gdpr-check

An agentic RAG assistant that checks a proposed AI use case against the **EU AI Act** and the **GDPR** and drafts a cited assessment for human review.

> **Not legal advice.** The output is a draft for a reviewer (for example legal, data protection or IT security). Only the texts published in the Official Journal of the European Union are authentic.

**Status: version 0.1, work in progress.** What works today: getting both regulations from EUR-Lex and splitting them into citable chunks, checked against the real texts, with tests. Retrieval, the agent and the API follow (see [Roadmap](#roadmap)).

## Why

A small local model asked "In two sentences: what is the EU AI Act?" (`llama3.2:3b`, December 2026) answered that it is *"a proposed regulation"*. It was adopted as Regulation (EU) 2024/1689 and has been in force since 1 August 2024. A model answering from its training data alone can be out of date and cannot say where an answer comes from. This project makes every statement point to an article of the current text, and refuses when it finds no source.

## What it will do

A department describes an AI use case, for example *"HR wants an AI to pre-screen job applications"*. The agent:

1. asks follow-up questions when information is missing,
2. proposes an AI Act risk class with the articles and annex points it relies on,
3. checks GDPR points: personal data, legal basis, whether a data protection impact assessment is likely needed,
4. lists the resulting obligations as a checklist, each with its source,
5. stops for human approval: nothing is final without a reviewer.

A plain Q&A mode answers questions about both texts, always with citations.

## Design

| Part | Choice | Why |
|---|---|---|
| Legal texts | EUR-Lex HTML, split per article paragraph and annex point | Every chunk is a precise citation, e.g. `EU AI Act (Regulation (EU) 2024/1689), Article 5(1)` |
| Vector database | Qdrant (local, Docker) | Open source, runs locally; Azure AI Search as an alternative backend later |
| Models | Ollama locally; Azure OpenAI optional | Local mode keeps all data on the machine; the cloud is a switch, not a requirement |
| Agent | LangGraph (planned) | Explicit steps, follow-up questions and a human approval step |
| API | FastAPI (planned) | A service other systems can call; a C# client with Semantic Kernel is planned |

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

Local services (needed from the next version on):

```bash
sudo docker compose up -d
sudo docker compose exec ollama ollama pull llama3.2:3b
```

## Roadmap

1. **Version 1 (local):** embeddings and Qdrant, Q&A with citations, risk classification, FastAPI, about 20 test cases.
2. **Version 2:** full intake flow with human approval, C# client with Semantic Kernel, Azure OpenAI and Azure AI Search, about 40 test cases.
3. **Version 3:** serving the model with vLLM on a rented GPU, measured against Ollama.

Each version reports measured results: correct risk class, correct articles cited, time per assessment.

## Sources and licences

- **Legal texts:** © European Union, [EUR-Lex](https://eur-lex.europa.eu/). Regulation (EU) 2024/1689 (AI Act) and Regulation (EU) 2016/679 (GDPR). Reuse is authorised provided the source is acknowledged, under Commission Decision 2011/833/EU. Only the Official Journal of the European Union is authentic. The texts are not redistributed here.
- **Model:** Llama 3.2 3B is used under the Llama 3.2 Community License and Acceptable Use Policy. The policy's restriction for people and companies in the EU applies to the multimodal (vision) models, not to the 1B and 3B text models.
- **Code:** MIT, see [LICENSE](LICENSE).
