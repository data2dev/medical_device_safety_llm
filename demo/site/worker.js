// Similar-event search in the browser. The steps match src/maude_signal/search/engine.py:
// filter, embed the query, take the closest narratives, re-order them with a cross-encoder,
// and show narratives that differ only in numbers once.
import {
  env, pipeline, AutoTokenizer, AutoModelForSequenceClassification,
} from "./vendor/transformers.min.js";

const POOL = 50; // the app re-orders 200; fewer here keeps a search to a few seconds
const BATCH = 10;
env.allowLocalModels = false;
env.backends.onnx.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;

let ready;
const say = (text) => postMessage({ type: "status", text });

async function getBytes(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

async function getTexts() {
  const bytes = await getBytes("data/texts.bin");
  // Some servers unpack gzip on the way; check for its two marker bytes.
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return JSON.parse(new TextDecoder().decode(bytes));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).json();
}

async function load(cfg) {
  const progress = {};
  const progress_callback = (p) => {
    if (p.status !== "progress" || !p.total) return;
    progress[p.file + p.name] = [p.loaded, p.total];
    const mb = Object.values(progress).reduce((s, [a]) => s + a, 0) / 1e6;
    say(`Downloading the search models: ${mb.toFixed(0)} MB. Your browser keeps them for next time.`);
  };
  const opts = { dtype: "q8", device: "wasm", progress_callback };
  say("Downloading the reports…");
  const [reports, texts, vectors] = await Promise.all([
    fetch("data/reports.json").then((r) => r.json()),
    getTexts(),
    getBytes("data/vectors.bin").then((b) => new Int8Array(b.buffer)),
  ]);
  const embed = await pipeline("feature-extraction", cfg.embed_model, opts);
  const tokenizer = await AutoTokenizer.from_pretrained(cfg.rerank_model, { progress_callback });
  const reranker = await AutoModelForSequenceClassification.from_pretrained(cfg.rerank_model, opts);
  return { cfg, reports, texts, vectors, embed, tokenizer, reranker, lower: null };
}

async function search(s, { query, group, type, contains, k }) {
  const { reports: r, texts, vectors, cfg } = s;
  const phrase = contains.trim().toLowerCase();
  if (phrase && !s.lower) s.lower = texts.map((t) => t.toLowerCase());
  const newest = new Map(); // document -> its newest matching report (rows are newest first)
  const familySize = new Map();
  for (let i = 0; i < r.key.length; i++) {
    if (group !== "" && r.group[i] !== Number(group)) continue;
    if (type && r.type[i] !== type) continue;
    if (phrase && !s.lower[r.doc[i]].includes(phrase)) continue;
    if (!newest.has(r.doc[i])) newest.set(r.doc[i], i);
    familySize.set(r.family[i], (familySize.get(r.family[i]) || 0) + 1);
  }
  if (!newest.size) return [];
  say("Searching…");
  // bge models use the first token's vector ("cls") as the sentence embedding.
  const q = (await s.embed(cfg.query_prefix + query, { pooling: "cls", normalize: true })).data;
  const near = [];
  for (const doc of newest.keys()) {
    let dot = 0;
    const at = doc * cfg.dim;
    for (let j = 0; j < cfg.dim; j++) dot += q[j] * vectors[at + j];
    near.push([dot, doc]);
  }
  near.sort((a, b) => b[0] - a[0]);
  const docs = near.slice(0, POOL).map(([, doc]) => doc);
  docs.sort((a, b) => texts[a].length - texts[b].length); // similar lengths batch faster
  const scored = [];
  for (let i = 0; i < docs.length; i += BATCH) {
    say(`Reading the closest reports: ${i} of ${docs.length}…`);
    const part = docs.slice(i, i + BATCH);
    const inputs = s.tokenizer(part.map(() => query), {
      text_pair: part.map((d) => texts[d]), padding: true, truncation: true, max_length: 256,
    });
    const { logits } = await s.reranker(inputs);
    part.forEach((doc, n) => scored.push([logits.data[n], doc]));
  }
  scored.sort((a, b) => b[0] - a[0]);
  const hits = [];
  const seen = new Set();
  for (const [, doc] of scored) {
    const i = newest.get(doc);
    if (seen.has(r.family[i])) continue;
    seen.add(r.family[i]);
    hits.push({
      key: r.key[i], group: r.group[i], date: r.date[i], type: r.type[i], brand: r.brand[i],
      model: r.model[i], label: r.label[i], same: familySize.get(r.family[i]), text: texts[doc],
    });
    if (hits.length === k) break;
  }
  return hits;
}

onmessage = async ({ data }) => {
  try {
    ready ??= load(data.cfg);
    const hits = await search(await ready, data);
    postMessage({ type: "hits", hits });
  } catch (e) {
    ready = undefined; // a failed download can be tried again
    postMessage({ type: "error", text: String(e && e.message ? e.message : e) });
  }
};
