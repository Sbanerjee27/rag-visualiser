/* ============================================================================
   RAG Visualiser — see embeddings & retrieval happen
   ----------------------------------------------------------------------------
   A single-file, no-build-step teaching app. The whole RAG pipeline runs in
   the browser:

     1 Chunk            articles -> small text chunks
     2 Embed            each chunk -> a 384-number meaning fingerprint
     3 Store            fingerprints kept in memory (a real system: vector DB)
     4 Embed question   the question gets a fingerprint from the SAME model
     5 Nearest neighbours  cosine similarity ranks every chunk
     6 Build context    top-k chunks are pasted into an LLM prompt
     7 Answer           (simulated here — no LLM is called)

   Real embeddings come from Transformers.js running Xenova/all-MiniLM-L6-v2
   locally in the browser. If that fails to load, a clearly-labelled toy
   fallback keeps the demo working without misrepresenting the numbers.

   The pure functions at the top (chunking, cosine, PCA, toy embedding) have
   no DOM dependencies and are exported so they can be unit-tested in Node.
   ============================================================================ */

/* ----------------------------------------------------------------------------
   1. Pure logic (no DOM) — exported for tests
   ---------------------------------------------------------------------------- */

/**
 * Split text into sentences. Deliberately simple: split on ., ! or ?
 * followed by whitespace. Good enough for a teaching demo; production
 * chunkers also respect headings, tables and token limits.
 */
export function splitSentences(text) {
  return text
    .replace(/\s+/g, ' ')
    .trim()
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

/**
 * Chunk an article body into groups of `sentencesPerChunk` sentences.
 * Returns an array of chunk strings.
 */
export function chunkText(body, sentencesPerChunk = 2) {
  const sentences = splitSentences(body);
  const chunks = [];
  for (let i = 0; i < sentences.length; i += sentencesPerChunk) {
    chunks.push(sentences.slice(i, i + sentencesPerChunk).join(' '));
  }
  return chunks;
}

/** L2-normalise a vector (make its length 1). Returns a plain Array. */
export function normalize(vec) {
  const norm = Math.sqrt(vec.reduce((sum, v) => sum + v * v, 0)) || 1;
  return Array.from(vec, (v) => v / norm);
}

/**
 * Cosine similarity: the cosine of the angle between two vectors.
 * 1 = same direction (same meaning), 0 = unrelated, -1 = opposite.
 * For normalised vectors this is just the dot product.
 */
export function cosineSimilarity(a, b) {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}

/**
 * Deterministic toy embedding used ONLY as a labelled fallback when the real
 * model cannot load. Hashing trick: each word (and word pair) is hashed to
 * a dimension with a random-looking sign, then the vector is normalised.
 * Texts sharing words land somewhat close — enough to demonstrate the
 * pipeline, but these are NOT semantic model embeddings.
 */
export function toyEmbed(text, dims = 384) {
  const vec = new Array(dims).fill(0);
  const words = text.toLowerCase().match(/[a-z0-9']+/g) || [];
  const features = [...words];
  for (let i = 0; i + 1 < words.length; i++) features.push(words[i] + ' ' + words[i + 1]);

  for (const feature of features) {
    // FNV-1a hash: simple, deterministic across runs and machines.
    let hash = 0x811c9dc5;
    for (let i = 0; i < feature.length; i++) {
      hash ^= feature.charCodeAt(i);
      hash = Math.imul(hash, 0x01000193);
    }
    const index = Math.abs(hash) % dims;
    const sign = (hash & 0x100) === 0 ? 1 : -1;
    vec[index] += sign;
  }
  return normalize(vec);
}

/**
 * Project high-dimensional vectors down to 2D with PCA (principal component
 * analysis), so we can draw a "meaning map".
 *
 * Implementation note: with few points (n) but many dimensions (d = 384),
 * it is cheaper to work with the n×n Gram matrix G = X·Xᵀ of the centred
 * data X than the d×d covariance matrix. The top eigenvectors of G give the
 * principal-component scores directly. We find them with power iteration
 * (repeatedly multiply by G and renormalise — converges to the dominant
 * eigenvector), then deflate to get the second component.
 *
 * Returns [{x, y}, ...] aligned with the input order.
 */
export function pcaProject(vectors) {
  const n = vectors.length;
  if (n === 0) return [];
  if (n === 1) return [{ x: 0, y: 0 }];

  const d = vectors[0].length;

  // Centre the data: subtract the mean vector so PCA looks at spread,
  // not at where the cloud happens to sit.
  const mean = new Array(d).fill(0);
  for (const v of vectors) for (let j = 0; j < d; j++) mean[j] += v[j] / n;
  const X = vectors.map((v) => Array.from(v, (val, j) => val - mean[j]));

  // Gram matrix G[i][k] = dot(X[i], X[k]).
  const G = X.map((xi) => X.map((xk) => xi.reduce((sum, val, j) => sum + val * xk[j], 0)));

  // Power iteration for the dominant eigenvector of a symmetric matrix.
  function topEigenvector(matrix) {
    // Deterministic start vector (no randomness -> stable map between renders).
    let v = Array.from({ length: n }, (_, i) => Math.sin(i + 1) + 1.5);
    let eigenvalue = 0;
    for (let iter = 0; iter < 200; iter++) {
      const w = matrix.map((row) => row.reduce((sum, val, j) => sum + val * v[j], 0));
      const norm = Math.sqrt(w.reduce((sum, val) => sum + val * val, 0));
      if (norm < 1e-12) return { vector: new Array(n).fill(0), eigenvalue: 0 };
      const next = w.map((val) => val / norm);
      const change = Math.sqrt(next.reduce((sum, val, j) => sum + (val - v[j]) ** 2, 0));
      v = next;
      eigenvalue = norm; // Rayleigh quotient approx. for unit v
      if (change < 1e-10) break;
    }
    return { vector: v, eigenvalue };
  }

  const first = topEigenvector(G);

  // Deflate: remove the first component's contribution, then repeat.
  const G2 = G.map((row, i) =>
    row.map((val, k) => val - first.eigenvalue * first.vector[i] * first.vector[k]),
  );
  const second = topEigenvector(G2);

  // Component scores: sqrt(eigenvalue) * eigenvector gives coordinates whose
  // spread matches the variance along each principal axis.
  const sx = Math.sqrt(Math.max(first.eigenvalue, 0));
  const sy = Math.sqrt(Math.max(second.eigenvalue, 0));
  return vectors.map((_, i) => ({
    x: sx * first.vector[i],
    y: sy * second.vector[i],
  }));
}

/* ----------------------------------------------------------------------------
   2. Embedding engine: real MiniLM via Transformers.js, toy fallback
   ---------------------------------------------------------------------------- */

const MODEL_ID = 'Xenova/all-MiniLM-L6-v2';
const TRANSFORMERS_CDN = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers';

const engine = {
  mode: 'idle', // 'idle' | 'loading' | 'real' | 'fallback'
  extractor: null,
  loadPromise: null,
};

/**
 * Load the embedding model once (singleton). `onProgress` receives
 * {label, percent} updates for the progress bar. Resolves to the mode:
 * 'real' if MiniLM loaded, 'fallback' if anything went wrong.
 */
async function loadEngine(onProgress) {
  if (engine.mode === 'real' || engine.mode === 'fallback') return engine.mode;
  if (engine.loadPromise) return engine.loadPromise;

  engine.mode = 'loading';
  engine.loadPromise = (async () => {
    try {
      onProgress({ label: 'Downloading Transformers.js library…', percent: 5 });
      const { pipeline, env } = await import(TRANSFORMERS_CDN);
      env.allowLocalModels = false; // always fetch from the Hugging Face CDN
      env.useBrowserCache = true;   // cache the model so revisits are instant

      engine.extractor = await pipeline('feature-extraction', MODEL_ID, {
        dtype: 'q8', // quantized: ~23 MB instead of ~90 MB, tiny quality cost
        progress_callback: (p) => {
          if (p.status === 'progress' && p.total) {
            const pct = Math.round((p.loaded / p.total) * 100);
            onProgress({
              label: `Downloading ${MODEL_ID} (${p.file || 'model'}) — ${pct}%`,
              percent: Math.max(8, pct),
            });
          } else if (p.status === 'ready') {
            onProgress({ label: 'Model ready.', percent: 100 });
          }
        },
      });
      engine.mode = 'real';
    } catch (err) {
      // CDN blocked, offline, old browser, WebAssembly unavailable, etc.
      // Fall back to the toy embedding — and say so loudly in the UI.
      console.warn('MiniLM failed to load, using toy fallback:', err);
      engine.mode = 'fallback';
    }
    return engine.mode;
  })();

  return engine.loadPromise;
}

/** Embed one text into a normalised 384-dimension vector (plain Array). */
async function embedText(text) {
  if (engine.mode === 'real' && engine.extractor) {
    const output = await engine.extractor(text, { pooling: 'mean', normalize: true });
    return Array.from(output.data); // Float32Array -> plain Array
  }
  return toyEmbed(text);
}

/* ----------------------------------------------------------------------------
   3. App state
   ---------------------------------------------------------------------------- */

const ARTICLE_COLORS = ['#2dd4bf', '#f59e0b', '#818cf8', '#f472b6', '#a3e635', '#38bdf8'];

const state = {
  articles: [
    {
      id: 'a1',
      title: 'Sick Leave Policy — Annual Allowance',
      body: 'Employees get 12 days of sick leave per year. Sick leave is paid leave for when you are unwell and cannot work. Unused sick leave does not carry over to the next year.',
    },
    {
      id: 'a2',
      title: 'Sick Leave Policy — Consecutive Days',
      body: 'You cannot take sick leave two days together. If you are sick for more than one day, speak to your manager about extended leave. A medical certificate is required for absences longer than three days.',
    },
  ],
  chunks: [],        // [{id, articleIndex, articleTitle, text, vector}]
  fingerprintsStale: true,
  query: null,       // {text, vector, ranked: [{chunk, score}], topK}
  topK: 2,
  walkthroughRunning: false,
};

let articleSeq = 2;

/* ----------------------------------------------------------------------------
   4. DOM helpers + rendering (browser only)
   ---------------------------------------------------------------------------- */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];

function escapeHtml(str) {
  return str.replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
}

function articleColor(index) {
  return ARTICLE_COLORS[index % ARTICLE_COLORS.length];
}

/* ---------- Pipeline stepper ---------- */

function setStep(activeStep, doneThrough = activeStep - 1) {
  $$('#stepper-list li').forEach((li) => {
    const step = Number(li.dataset.step);
    li.classList.toggle('active', step === activeStep);
    li.classList.toggle('done', step <= doneThrough);
  });
}

/* ---------- Article editors ---------- */

function renderArticles() {
  const list = $('#articles-list');
  list.innerHTML = '';
  state.articles.forEach((article, index) => {
    const wrap = document.createElement('div');
    wrap.className = 'article-editor';
    wrap.innerHTML = `
      <div class="article-head">
        <span class="article-label article-color-${index % ARTICLE_COLORS.length}">Article ${String.fromCharCode(65 + index)}</span>
        <input type="text" value="${escapeHtml(article.title)}" aria-label="Article title" />
        <button class="remove-article" type="button" title="Remove article" aria-label="Remove article">✕</button>
      </div>
      <textarea aria-label="Article body">${escapeHtml(article.body)}</textarea>
    `;
    const [titleInput, removeBtn] = [wrap.querySelector('input'), wrap.querySelector('.remove-article')];
    const bodyInput = wrap.querySelector('textarea');
    titleInput.addEventListener('input', () => { article.title = titleInput.value; markStale(); });
    bodyInput.addEventListener('input', () => { article.body = bodyInput.value; markStale(); });
    removeBtn.addEventListener('click', () => {
      if (state.articles.length <= 1) return; // keep at least one article
      state.articles = state.articles.filter((a) => a.id !== article.id);
      renderArticles();
      markStale();
    });
    list.appendChild(wrap);
  });
}

function markStale() {
  if (state.chunks.length > 0) {
    state.fingerprintsStale = true;
    $('#stale-note').hidden = false;
  }
}

/* ---------- Fingerprint visualisation ----------
   First 24 dimensions as signed bars around a centre zero line:
   teal grows up (positive), amber grows down (negative).
   Tap/hover a bar to read its exact value. Full vector is expandable. */

function fingerprintHtml(vector, label) {
  const shown = vector.slice(0, 24);
  const maxAbs = Math.max(...shown.map(Math.abs), 0.01);
  const bars = shown.map((value, i) => {
    const heightPct = Math.max(4, (Math.abs(value) / maxAbs) * 48); // % of half-height
    const cls = value >= 0 ? 'pos' : 'neg';
    return `<div class="fp-bar-wrap" data-dim="${i}" data-value="${value.toFixed(4)}"
                 title="dimension ${i}: ${value.toFixed(4)}">
              <div class="fp-bar ${cls}" style="height:${heightPct}%"></div>
            </div>`;
  }).join('');
  const fullVector = '[' + vector.map((v) => v.toFixed(4)).join(', ') + ']';
  return `
    <div class="fingerprint" data-label="${escapeHtml(label)}">
      <div class="fp-bars">${bars}</div>
      <div class="fp-readout">Tap a bar to see its value · showing dimensions 0–23 of ${vector.length}</div>
      <details class="fp-full">
        <summary>Show full ${vector.length}-dimension vector</summary>
        <pre>${fullVector}</pre>
        <button class="btn btn-ghost copy-btn" type="button">Copy vector</button>
      </details>
    </div>`;
}

/** Wire tap/hover readouts + copy buttons inside a container. */
function wireFingerprints(container) {
  container.querySelectorAll('.fingerprint').forEach((fp) => {
    const readout = fp.querySelector('.fp-readout');
    const defaultText = readout.textContent;
    fp.querySelectorAll('.fp-bar-wrap').forEach((bar) => {
      const show = () => {
        readout.textContent = `dimension ${bar.dataset.dim} = ${bar.dataset.value}`;
      };
      bar.addEventListener('mouseenter', show);
      bar.addEventListener('click', show);
      bar.addEventListener('mouseleave', () => { readout.textContent = defaultText; });
    });
    const copyBtn = fp.querySelector('.copy-btn');
    if (copyBtn) {
      copyBtn.addEventListener('click', async () => {
        const text = fp.querySelector('pre').textContent;
        try {
          await navigator.clipboard.writeText(text);
          copyBtn.textContent = 'Copied ✓';
        } catch {
          copyBtn.textContent = 'Copy failed — long-press the text instead';
        }
        setTimeout(() => { copyBtn.textContent = 'Copy vector'; }, 2000);
      });
    }
  });
}

/* ---------- Chunk cards ---------- */

function renderChunks() {
  const list = $('#chunks-list');
  if (state.chunks.length === 0) return; // keep the empty-state note
  const retrievedIds = new Set(
    state.query ? state.query.ranked.slice(0, state.topK).map((r) => r.chunk.id) : [],
  );
  list.innerHTML = state.chunks.map((chunk) => `
    <article class="chunk-card ${retrievedIds.has(chunk.id) ? 'retrieved' : ''}"
             style="border-left-color:${articleColor(chunk.articleIndex)}">
      <div class="chunk-meta">
        <span class="chunk-id">${chunk.id}</span>
        <span class="chunk-source">from “${escapeHtml(chunk.articleTitle)}”</span>
        ${retrievedIds.has(chunk.id) ? '<span class="retrieved-tag">✓ retrieved</span>' : ''}
      </div>
      <p class="chunk-text">${escapeHtml(chunk.text)}</p>
      ${fingerprintHtml(chunk.vector, chunk.id)}
    </article>
  `).join('');
  wireFingerprints(list);
  $$('.dims-count').forEach((el) => { el.textContent = state.chunks[0].vector.length; });
}

/* ---------- Meaning map (PCA scatter, SVG) ---------- */

function renderMeaningMap() {
  const container = $('#meaning-map');
  if (state.chunks.length === 0) return;

  // Project chunks (+ query, if asked) together so they share one map.
  const vectors = state.chunks.map((c) => c.vector);
  const labels = state.chunks.map((c) => c.id);
  if (state.query) {
    vectors.push(state.query.vector);
    labels.push('❓ You');
  }
  const points = pcaProject(vectors);

  const W = 720;
  const H = 420;
  const PAD = 56;
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const span = (arr) => Math.max(...arr) - Math.min(...arr) || 1;
  const xScale = (x) => PAD + ((x - Math.min(...xs)) / span(xs)) * (W - 2 * PAD);
  const yScale = (y) => H - PAD - ((y - Math.min(...ys)) / span(ys)) * (H - 2 * PAD);

  const retrievedIds = new Set(
    state.query ? state.query.ranked.slice(0, state.topK).map((r) => r.chunk.id) : [],
  );
  const queryPoint = state.query ? points[points.length - 1] : null;

  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="2D meaning map of chunk embeddings">`;
  // Faint gridlines through the centre.
  svg += `<line x1="${PAD}" y1="${H / 2}" x2="${W - PAD}" y2="${H / 2}" stroke="#2a3340" stroke-dasharray="4 5"/>`;
  svg += `<line x1="${W / 2}" y1="${PAD}" x2="${W / 2}" y2="${H - PAD}" stroke="#2a3340" stroke-dasharray="4 5"/>`;

  // Lines from the query to its retrieved neighbours.
  if (queryPoint) {
    state.chunks.forEach((chunk, i) => {
      if (!retrievedIds.has(chunk.id)) return;
      svg += `<line x1="${xScale(queryPoint.x)}" y1="${yScale(queryPoint.y)}"
                    x2="${xScale(points[i].x)}" y2="${yScale(points[i].y)}"
                    stroke="#34d399" stroke-width="2" stroke-dasharray="6 4" opacity="0.85"/>`;
    });
  }

  // Chunk points.
  state.chunks.forEach((chunk, i) => {
    const cx = xScale(points[i].x);
    const cy = yScale(points[i].y);
    const retrieved = retrievedIds.has(chunk.id);
    svg += `
      <circle cx="${cx}" cy="${cy}" r="${retrieved ? 13 : 10}"
              fill="${articleColor(chunk.articleIndex)}"
              stroke="${retrieved ? '#34d399' : '#0d1117'}" stroke-width="${retrieved ? 3.5 : 2}"/>
      <text class="map-label" x="${cx}" y="${cy - 18}" text-anchor="middle">${chunk.id}</text>
      <text class="map-label-dim" x="${cx}" y="${cy + 26}" text-anchor="middle">${escapeHtml(chunk.articleTitle.split('—')[1]?.trim() || chunk.articleTitle)}</text>`;
  });

  // Query point: a distinct indigo diamond.
  if (queryPoint) {
    const cx = xScale(queryPoint.x);
    const cy = yScale(queryPoint.y);
    svg += `
      <rect x="${cx - 11}" y="${cy - 11}" width="22" height="22" rx="4"
            transform="rotate(45 ${cx} ${cy})" fill="#818cf8" stroke="#e6edf3" stroke-width="2"/>
      <text class="map-label" x="${cx}" y="${cy - 22}" text-anchor="middle">❓ Your question</text>`;
  }

  svg += `<text class="map-label-dim" x="${W - PAD}" y="${H - 14}" text-anchor="end">principal component 1 →</text>`;
  svg += `<text class="map-label-dim" x="14" y="${PAD - 18}">principal component 2 ↑</text>`;
  svg += '</svg>';
  container.innerHTML = svg;
}

/* ---------- Chunk-vs-chunk similarity matrix ---------- */

function renderSimilarityMatrix() {
  const container = $('#similarity-matrix');
  const insight = $('#similarity-insight');
  if (state.chunks.length === 0) return;

  const header = state.chunks.map((c) => `<th>${c.id}</th>`).join('');
  const rows = state.chunks.map((rowChunk) => {
    const cells = state.chunks.map((colChunk) => {
      const sim = cosineSimilarity(rowChunk.vector, colChunk.vector);
      const pct = Math.round(sim * 100);
      // Teal intensity grows with similarity; diagonal is muted (always 100%).
      const bg = rowChunk.id === colChunk.id
        ? 'rgba(159,176,193,0.12)'
        : `rgba(45,212,191,${Math.max(0, sim) * 0.45})`;
      return `<td style="background:${bg}">${pct}%</td>`;
    }).join('');
    return `<tr><th>${rowChunk.id}</th>${cells}</tr>`;
  }).join('');

  container.innerHTML = `<table><thead><tr><th></th>${header}</tr></thead><tbody>${rows}</tbody></table>`;

  // Plain-language insight: the most similar pair from *different* articles.
  let best = null;
  state.chunks.forEach((a) => {
    state.chunks.forEach((b) => {
      if (a.articleIndex >= b.articleIndex) return;
      const sim = cosineSimilarity(a.vector, b.vector);
      if (!best || sim > best.sim) best = { a, b, sim };
    });
  });
  if (best) {
    insight.hidden = false;
    insight.innerHTML =
      `💡 <strong>${best.a.id}</strong> and <strong>${best.b.id}</strong> are the closest pair across articles ` +
      `at <strong>${Math.round(best.sim * 100)}%</strong> similar — neighbours on the meaning map, ` +
      `but nowhere near 100%. Shared topic, different meaning: similar fingerprints, not identical ones.`;
  } else {
    insight.hidden = true;
  }
}

/* ----------------------------------------------------------------------------
   5. Pipeline actions
   ---------------------------------------------------------------------------- */

function updateEngineBadge() {
  const badge = $('#engine-badge');
  if (engine.mode === 'real') {
    badge.textContent = `Embedding engine: ${MODEL_ID} (real, in-browser)`;
    badge.className = 'badge badge-real';
    $('#fallback-banner').hidden = true;
  } else if (engine.mode === 'fallback') {
    badge.textContent = 'Embedding engine: toy fallback (not real model numbers)';
    badge.className = 'badge badge-fallback';
    $('#fallback-banner').hidden = false;
  } else if (engine.mode === 'loading') {
    badge.textContent = 'Embedding engine: loading…';
    badge.className = 'badge';
  }
}

/** Steps 1–3: chunk every article, embed each chunk, "store" the vectors. */
async function generateFingerprints() {
  const btn = $('#embed-btn');
  btn.disabled = true;
  btn.textContent = 'Working…';
  setStep(1, 0);

  // Load the model first (with progress), or fall back honestly.
  const progressBox = $('#model-progress');
  if (engine.mode === 'idle' || engine.mode === 'loading') {
    progressBox.hidden = false;
    await loadEngine(({ label, percent }) => {
      $('#model-progress-label').textContent = label;
      $('#model-progress-fill').style.width = `${percent}%`;
    });
    progressBox.hidden = true;
  }
  updateEngineBadge();

  // Step 1: chunk.
  const sentencesPerChunk = Number($('#chunk-size').value);
  const pending = [];
  state.articles.forEach((article, articleIndex) => {
    chunkText(article.body, sentencesPerChunk).forEach((text, i) => {
      pending.push({
        id: `${String.fromCharCode(65 + articleIndex)}${i + 1}`,
        articleIndex,
        articleTitle: article.title,
        text,
        vector: null,
      });
    });
  });

  // Step 2: embed each chunk. (Step 3 "store" = keeping them in state;
  // a production system would upsert them into a vector database here.)
  setStep(2, 1);
  for (const chunk of pending) {
    chunk.vector = await embedText(chunk.text);
  }
  state.chunks = pending;
  state.fingerprintsStale = false;
  state.query = null; // old query no longer matches the new chunk set
  $('#stale-note').hidden = true;
  $('#query-result').hidden = true;
  $('#context-panel').hidden = true;
  $('#answer-empty').hidden = false;

  setStep(3, 2);
  renderChunks();
  renderMeaningMap();
  renderSimilarityMatrix();

  btn.disabled = false;
  btn.textContent = 'Generate fingerprints';
}

/** Steps 4–7: embed the question, rank chunks, build context, answer. */
async function askQuestion(questionText) {
  const question = questionText.trim();
  if (!question) return;

  // Make sure we have fresh fingerprints to search against.
  if (state.chunks.length === 0 || state.fingerprintsStale) {
    await generateFingerprints();
  }

  const askBtn = $('#ask-btn');
  askBtn.disabled = true;
  askBtn.textContent = 'Thinking…';

  // Step 4: embed the question with the SAME model as the chunks.
  setStep(4, 3);
  const queryVector = await embedText(question);

  // Step 5: cosine similarity against every chunk, ranked nearest-first.
  setStep(5, 4);
  const ranked = state.chunks
    .map((chunk) => ({ chunk, score: cosineSimilarity(queryVector, chunk.vector) }))
    .sort((a, b) => b.score - a.score);

  state.query = { text: question, vector: queryVector, ranked };

  renderQueryResult();
  renderChunks();       // highlight retrieved chunk cards
  renderMeaningMap();   // query point + neighbour lines
  renderContextAndAnswer();

  setStep(7, 6);
  askBtn.disabled = false;
  askBtn.textContent = 'Ask';
}

/** Query fingerprint + ranked similarity bars. */
function renderQueryResult() {
  const { text, vector, ranked } = state.query;
  const box = $('#query-result');
  box.hidden = false;

  $('#query-fingerprint').innerHTML =
    `<p class="chunk-text">“${escapeHtml(text)}”</p>` + fingerprintHtml(vector, 'query');
  wireFingerprints($('#query-fingerprint'));

  $('#ranking-list').innerHTML = ranked.map(({ chunk, score }, i) => {
    const retrieved = i < state.topK;
    const pct = Math.max(0, Math.min(100, Math.round(score * 100)));
    return `
      <div class="rank-row ${retrieved ? 'retrieved' : ''}">
        <div class="rank-head">
          <span class="rank-title">#${i + 1} · ${chunk.id} — ${escapeHtml(chunk.articleTitle)}
            ${retrieved ? '<span class="retrieved-tag">✓ retrieved (top-' + state.topK + ')</span>' : ''}</span>
          <span class="rank-score">${score.toFixed(3)} (${pct}%)</span>
        </div>
        <div class="rank-bar-track"><div class="rank-bar-fill" style="width:${pct}%"></div></div>
        <p class="rank-text">${escapeHtml(chunk.text)}</p>
      </div>`;
  }).join('');
}

/**
 * Steps 6–7: assemble the exact LLM context, then compose a simulated
 * extractive answer from the retrieved chunks (no LLM is called).
 */
function renderContextAndAnswer() {
  if (!state.query) return;
  const { text, ranked } = state.query;
  const retrieved = ranked.slice(0, state.topK);
  setStep(6, 5);

  // Step 6: the prompt a production system would send to the LLM.
  const contextLines = [
    'SYSTEM: You are a helpful HR assistant. Answer the question using ONLY the',
    'policy context below. If the context does not contain the answer, say so.',
    '',
    'CONTEXT:',
    ...retrieved.map(({ chunk }, i) =>
      `[${i + 1}] (${chunk.articleTitle}) ${chunk.text}`),
    '',
    `QUESTION: ${text}`,
    '',
    'ANSWER:',
  ];
  $('#context-text').textContent = contextLines.join('\n');

  // Step 7 (simulated): stitch the retrieved chunks' key sentences into an
  // answer, with a low-confidence guard when nothing really matched.
  const bestScore = retrieved[0]?.score ?? 0;
  const answerBox = $('#answer-box');
  if (bestScore < 0.25) {
    answerBox.className = 'answer-box low-confidence';
    answerBox.innerHTML =
      `⚠️ <strong>Low-confidence retrieval</strong> (best match only ${Math.round(bestScore * 100)}%). ` +
      `None of the stored chunks really answer “${escapeHtml(text)}”, so a well-built system should ` +
      `say <em>“I don’t have that information in the knowledge base”</em> rather than invent an answer. ` +
      `Retrieval always returns something — judging whether it is good enough is a design decision.`;
  } else {
    answerBox.className = 'answer-box';
    const facts = retrieved
      .map(({ chunk }) => splitSentences(chunk.text)[0])
      .filter(Boolean);
    answerBox.innerHTML =
      `Based on the retrieved policy chunks: <strong>${escapeHtml(facts.join(' '))}</strong>` +
      (retrieved.length > 1
        ? `<br><br><span class="rank-text">Notice how the answer combines ${retrieved.length} chunks ` +
          `(${retrieved.map(({ chunk }) => chunk.id).join(' + ')}) — embeddings fetched both neighbours, ` +
          `and the reading step combined their facts.</span>`
        : '');
  }

  $('#context-panel').hidden = false;
  $('#answer-empty').hidden = true;
  setStep(7, 6);
}

/* ----------------------------------------------------------------------------
   6. Walkthrough auto-demo
   ---------------------------------------------------------------------------- */

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function scrollToSection(id) {
  document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

/**
 * Plays the whole sick-leave story end to end: generate fingerprints,
 * inspect the map/matrix, then ask both example questions so suro can see
 * retrieval pick different neighbours for different meanings.
 */
async function playWalkthrough() {
  if (state.walkthroughRunning) return;
  state.walkthroughRunning = true;
  const btn = $('#walkthrough-btn');
  btn.disabled = true;
  btn.textContent = '▶ Walkthrough playing…';

  try {
    scrollToSection('section-articles');
    await sleep(900);
    await generateFingerprints();
    await sleep(1600);

    scrollToSection('section-map');
    await sleep(2400); // time to see A and B as neighbours, not twins

    scrollToSection('section-ask');
    $('#question-input').value = 'How many sick days can I take?';
    await sleep(900);
    await askQuestion('How many sick days can I take?');
    await sleep(2600);

    scrollToSection('section-answer');
    await sleep(2600);

    scrollToSection('section-ask');
    $('#question-input').value = 'Can I take Monday and Tuesday off sick?';
    await sleep(900);
    await askQuestion('Can I take Monday and Tuesday off sick?');
    await sleep(2200);

    scrollToSection('section-answer');
    await sleep(1600);
  } finally {
    state.walkthroughRunning = false;
    btn.disabled = false;
    btn.textContent = '▶ Play walkthrough';
  }
}

/* ----------------------------------------------------------------------------
   7. Wiring (browser only — guarded so Node can import the pure logic)
   ---------------------------------------------------------------------------- */

if (typeof document !== 'undefined') {
  renderArticles();
  setStep(1, 0);

  $('#add-article-btn').addEventListener('click', () => {
    articleSeq += 1;
    state.articles.push({
      id: `a${articleSeq}`,
      title: 'New article — give me a title',
      body: 'Write two or three sentences here. Each chunk of this text will get its own fingerprint.',
    });
    renderArticles();
    markStale();
  });

  $('#chunk-size').addEventListener('change', markStale);
  $('#embed-btn').addEventListener('click', generateFingerprints);
  $('#walkthrough-btn').addEventListener('click', playWalkthrough);

  $('#ask-form').addEventListener('submit', (event) => {
    event.preventDefault();
    askQuestion($('#question-input').value);
  });

  $$('.example-prompt').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('#question-input').value = btn.textContent.trim();
      askQuestion(btn.textContent.trim());
    });
  });

  // Top-k changes re-render retrieval/context from the existing ranking —
  // no re-embedding needed, exactly like tuning k in a real system.
  $('#topk-slider').addEventListener('input', (event) => {
    state.topK = Number(event.target.value);
    $('#topk-value').textContent = state.topK;
    if (state.query) {
      renderQueryResult();
      renderChunks();
      renderMeaningMap();
      renderContextAndAnswer();
    }
  });
}
