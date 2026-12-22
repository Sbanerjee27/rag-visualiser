# 🔍 RAG Visualiser — see embeddings & retrieval happen

An interactive, in-browser visualisation of **Retrieval-Augmented Generation (RAG)**:
chunking, real embeddings, cosine similarity, top-k retrieval and context assembly —
with every number visible.

Built as a learning project by a ServiceNow consultant getting hands-on with how
AI grounding actually works under the hood (the same machinery behind Now Assist
knowledge answers).

## ▶ Live demo

Once GitHub Pages is enabled for this repo, the app runs at:

**https://sbanerjee27.github.io/rag-visualiser/**

> Enabling Pages (one-time, repo owner): **Settings → Pages → Build and deployment →
> Source: “Deploy from a branch” → Branch: `main`, folder: `/ (root)` → Save.**
> The site appears at the URL above within a minute or two.

No build step, no server, no API key. The embedding model runs entirely in your
browser; the first visit downloads it (~23 MB) and caches it afterwards.

## Run locally

```bash
git clone https://github.com/Sbanerjee27/rag-visualiser.git
cd rag-visualiser
python3 -m http.server 8000
# open http://localhost:8000
```

(Any static file server works. Opening `index.html` directly via `file://` may
block the ES-module/CDN imports in some browsers, so a local server is best.)

## How RAG works — the 7 steps, with the sick-leave example

The demo starts with two knowledge articles:

- **Article A:** “Employees get **12 days** of sick leave per year…”
- **Article B:** “You **cannot take sick leave two days together**…”

Both mention sick leave — so do they generate the same numbers? This app lets
you see the answer: **similar fingerprints, not identical ones**, and retrieval
fetches both so the model can combine their facts.

1. **Chunk** — articles are chopped into small pieces (1–3 sentences each).
2. **Embed** — each chunk becomes a 384-number *meaning fingerprint* (an embedding).
   Similar meanings land close together, even with no shared words.
3. **Store** — fingerprints are kept ready for search (in production: a vector database).
4. **Embed question** — your question goes through the *same* model, becoming a
   fingerprint in the same meaning space.
5. **Nearest neighbours** — cosine similarity ranks every chunk; the top-k nearest
   are retrieved.
6. **Build context** — retrieved chunks are pasted into the LLM prompt as grounding material.
7. **Answer** — the LLM writes its answer *from that context*. (Simulated here —
   no LLM is called; the demo composes an extractive answer and labels it as such.)

Key ideas the visualisation makes concrete:

- **Embeddings do the finding; the model does the reading.** Retrieval is rough and
  topic-level; the LLM reads the actual retrieved text precisely.
- **Top-k over-fetches on purpose**, so one answer can combine “12 days per year”
  *and* “not two days together”.
- **Grounding quality is capped by retrieval quality and knowledge governance.**
  Stale or duplicate articles (12 days vs an old 10 days) get retrieved together
  and produce confident, blended wrong answers.
- **Low-similarity results need a guard.** Retrieval always returns *something*;
  try “How do I reset my password?” and watch the scores — a good system says
  “I don’t know” instead of inventing an answer.

## What to try

1. Hit **▶ Play walkthrough** and watch the whole pipeline run itself.
2. **Generate fingerprints**, then compare chunk A1 vs B1 in the similarity matrix —
   neighbours, not twins. Tap fingerprint bars to read exact values; expand a chunk
   to copy its full 384-dimension vector.
3. Ask **“How many sick days can I take?”**, then **“Can I take Monday and Tuesday
   off sick?”** — watch the ranking and the meaning map change with the meaning.
4. Drag the **top-k slider** (1–5) and see the retrieved set, context and answer update.
5. Edit an article (e.g. add a third, conflicting “10 days” policy) and re-embed —
   see how duplicate knowledge poisons retrieval.
6. Ask **“How do I reset my password?”** for the low-confidence path.

## Tech used

- Plain HTML/CSS/JavaScript — no framework, no build step, GitHub Pages-ready.
- [Transformers.js](https://huggingface.co/docs/transformers.js) via CDN, running
  [`Xenova/all-MiniLM-L6-v2`](https://huggingface.co/Xenova/all-MiniLM-L6-v2)
  (quantized `q8`, mean pooling, normalised) — **real 384-dimension embeddings,
  computed locally in the browser** via WebAssembly.
- Hand-rolled PCA (power iteration on the Gram matrix) for the 2D meaning map,
  cosine similarity, sentence chunking — all commented as teaching code in `app.js`.
- **Fallback:** if the model/CDN cannot load, a deterministic local toy embedding
  (hashing trick) keeps the demo working, clearly labelled “fallback mode” in the
  UI so the numbers are never misrepresented as real model output.

## About the model: MiniLM, 384 dimensions, and ONNX

Questions that came up while building this, answered plainly:

**Who made MiniLM?** Not me. **MiniLM** comes from Microsoft Research (2020):
a large language model *distilled* into a small student model that mimics the
teacher. **all-MiniLM-L6-v2** is the sentence-embedding version fine-tuned by
the Sentence Transformers team on over a billion sentence pairs, so similar
meanings land near each other. **Xenova** converted it to ONNX so it can run
in a web page via Transformers.js — no server, no API key. My part was the
pipeline around it: chunking, cosine ranking, the PCA map, context assembly.

**Why 384 numbers? Is that consistent across models?** No — embedding
dimension is a design choice each model makes:

| Model | Dimensions |
|---|---|
| MiniLM, BGE-small, E5-small | 384 |
| BGE-base, Nomic | 768 |
| Cohere Embed | 1,024 |
| OpenAI text-embedding-3-small | 1,536 |
| OpenAI text-embedding-3-large | 3,072 |

More dimensions = more axes to position meaning on, finer distinctions, but
more storage, slower search and higher cost, with diminishing returns. Two
rules matter in practice:

1. **Use the same model for documents and questions.** A 384-number vector
   and a 1,536-number vector live in different spaces; comparing them is
   meaningless.
2. **Switching embedding models means re-embedding everything** in the vector
   database — a real migration cost. (Some newer models use *Matryoshka*
   embeddings, trained so the vector can be truncated, e.g. 1,536 → 512, with
   only a small accuracy loss.)

**What is ONNX?** **Open Neural Network Exchange** (Microsoft + Facebook,
2017) — a portable file format for AI models, like PDF for models. Every
framework (PyTorch, TensorFlow, JAX) saves models in its own format; an ONNX
file describes the model neutrally — the computation graph plus the learned
weights — so any ONNX Runtime can execute it: server, phone, or browser
(via WebAssembly/WebGPU, as here).

Important distinction: **ONNX is the format of the model, not of the article.**
The article stays plain text. The browser downloads the model as an ONNX file
(~23 MB quantised), loads it, tokenises your article text into numbers, runs
them through the model, and out comes the 384-number fingerprint. ONNX is the
machine shipped in a crate any factory can assemble; the article is the raw
material; the embedding is what comes out.

**Can any model be converted to ONNX? Is there a size limit?** The format
has no hard size limit (very large models spill weights into external data
files). PyTorch (`torch.onnx.export`) and Hugging Face Optimum convert most
models — that is how the Xenova build used here was made. Catches: custom
operations ONNX doesn't define can block conversion, and dynamic shapes
(e.g. variable sequence length) must be declared. The real limit is
*running* it: a quantised 23 MB embedding model is happy on a phone, while a
7-billion-parameter LLM (4–14 GB) is convertible but impractical in a browser
tab. Convert almost anything; run it where the hardware can carry it.
Embedding models are tiny, which is why in-browser RAG works — the big
generative model is the part you call over an API, the same split as real
enterprise AI architecture.

**Quantisation:** the `q8` in this demo stores weights as 8-bit integers
instead of 32-bit floats — roughly 4× smaller, slightly less precise, much
faster to download and run.

## Roadmap

- [ ] Real vector database (e.g. pgvector / Qdrant) instead of in-memory storage
- [ ] Re-ranking retrieved chunks with a cross-encoder
- [ ] Hybrid search (keyword BM25 + embeddings) with score fusion
- [ ] Real LLM generation from the assembled context, with citations
- [ ] Chunking strategies compared side by side (fixed-size vs semantic)
- [ ] Similarity-threshold tuning and “I don’t know” calibration

## Interview-ready lines

- “Embeddings convert text into vectors where semantic similarity becomes geometric
  closeness, so retrieval becomes a nearest-neighbour search over meaning rather
  than exact keywords.”
- “Cosine similarity compares the direction of two embedding vectors; with
  normalised vectors it reduces to a dot product, which is why vector databases
  can search millions of chunks fast.”
- “Top-k retrieval deliberately over-fetches: embeddings do rough, topic-level
  finding, and the LLM does precise, sentence-level reading over the retrieved context.”
- “Grounding quality is capped by retrieval quality and knowledge governance —
  stale or duplicate source articles get retrieved together and produce confident,
  blended wrong answers.”
- “Embedding dimension is a model design choice — 384 for small models,
  thousands for large ones. What matters is using one model consistently,
  because changing it means re-embedding your whole knowledge base.”
- “ONNX is the open, framework-neutral format for deploying models — train
  anywhere, run anywhere, including fully in the browser.”
