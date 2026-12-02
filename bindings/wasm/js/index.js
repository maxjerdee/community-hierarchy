// community_hierarchy in the browser (and Node): the C++ core compiled to WebAssembly,
// run inside a worker so fits never block the page.
//
//   import { load } from "community-hierarchy";
//   const m = await load();
//   const run = m.fit(wins, draws, { num_nodes: N, num_groups: 5 }, { onProgress });
//   const result = await run.result;   // run.cancel() stops early with partial results
//
// wins and draws are edge lists: [[u, v], ...], [[u, v, w], ...] or {from, to, weight?}.
// A win [u, v] means u beats v (u ranks above v).  Node ids are integers in
// [0, num_nodes).

const isNode = typeof process !== "undefined" && !!(process.versions && process.versions.node)
  && typeof window === "undefined";

async function createWorker(workerURL) {
  const url = workerURL || new URL("./worker.js", import.meta.url);
  if (!isNode) {
    const w = new Worker(url, { type: "module" });
    return {
      post: (m, t) => w.postMessage(m, t || []),
      onMessage: (fn) => { w.onmessage = (e) => fn(e.data); },
      onError: (fn) => { w.onerror = (e) => fn(new Error(e.message || "community-hierarchy worker failed")); },
      terminate: () => w.terminate(),
    };
  }
  const nodeModule = "node:worker_threads";
  const { Worker: NodeWorker } = await import(/* @vite-ignore */ nodeModule);
  const w = new NodeWorker(url);
  return {
    post: (m, t) => w.postMessage(m, t || []),
    onMessage: (fn) => w.on("message", fn),
    onError: (fn) => w.on("error", fn),
    terminate: () => w.terminate(),
  };
}

/** Accepts [[u, v], ...], [[u, v, w], ...] or {from, to, weight?}. */
function normalizeEdges(edges, name) {
  if (!edges || (Array.isArray(edges) && edges.length === 0) ||
      (edges.from && edges.from.length === 0)) {
    return { from: new Int32Array(0), to: new Int32Array(0), weight: null };
  }
  let from, to, weight = null;
  if (Array.isArray(edges)) {
    from = new Int32Array(edges.length);
    to   = new Int32Array(edges.length);
    const weighted = edges.some((e) => e.length > 2);
    if (weighted) weight = new Float64Array(edges.length);
    edges.forEach((e, i) => {
      if (!Array.isArray(e) || e.length < 2)
        throw new TypeError(`${name} edge ${i}: expected [u, v] or [u, v, w]`);
      checkId(name, i, e[0]); checkId(name, i, e[1]);
      from[i] = e[0]; to[i] = e[1];
      if (weighted) weight[i] = e.length > 2 ? e[2] : 1;
    });
  } else if (edges && edges.from && edges.to) {
    if (edges.from.length !== edges.to.length ||
        (edges.weight && edges.weight.length !== edges.from.length))
      throw new TypeError(`${name}: from, to (and weight) must have the same length`);
    // Check before Int32Array.from, which would silently truncate 1.5 or wrap 2**32.
    for (let i = 0; i < edges.from.length; i++) {
      checkId(name, i, edges.from[i]); checkId(name, i, edges.to[i]);
    }
    from = Int32Array.from(edges.from);
    to   = Int32Array.from(edges.to);
    if (edges.weight) weight = Float64Array.from(edges.weight);
  } else {
    throw new TypeError(`${name} must be an array of [u, v(, w)] or {from, to, weight?}`);
  }
  if (weight) {
    for (let i = 0; i < weight.length; i++)
      if (!(Number.isFinite(weight[i]) && weight[i] > 0))
        throw new TypeError(`${name} edge ${i}: weight must be finite and positive`);
  }
  return { from, to, weight };
}

function checkId(name, i, id) {
  if (!Number.isInteger(id) || id < 0 || id > 0x7fffffff)
    throw new TypeError(`${name} edge ${i}: node ids must be non-negative integers`);
}

/** Every id must be < n (the C++ core checks again). */
function checkRange(name, from, to, n) {
  for (let i = 0; i < from.length; i++)
    if (from[i] >= n || to[i] >= n)
      throw new RangeError(`${name} edge ${i} (${from[i]}, ${to[i]}): node ids must be < num_nodes = ${n}`);
}

/**
 * Start the worker and load the wasm core.
 * @param {{workerURL?: string|URL}} [config]
 */
export async function load(config = {}) {
  const worker = await createWorker(config.workerURL);
  const pending = new Map();
  let nextId = 1;

  const ready = new Promise((resolve, reject) => {
    worker.onError((err) => {
      reject(err);
      for (const p of pending.values()) p.reject(err);
      pending.clear();
    });
    worker.onMessage((msg) => {
      if (msg.type === "ready") { resolve(); return; }
      const p = pending.get(msg.id);
      if (!p) return;
      if (msg.type === "progress") {
        if (p.onProgress) {
          const g = msg.progress;
          const done = g.burn_done + g.samples_done, total = g.burn_total + g.samples_total;
          p.onProgress({
            burnDone: g.burn_done, burnTotal: g.burn_total,
            samplesDone: g.samples_done, samplesTotal: g.samples_total,
            fraction: total > 0 ? done / total : 0,
            // Set on the one extra tick runner.js sends right before the
            // (synchronous, potentially slow-for-large-n) consensus/MDL/
            // coincidence-matrix computation -- lets a UI show "Summarizing..."
            // instead of appearing stuck at the last "Samples N / N" tick.
            ...(g.summarizing ? { summarizing: true } : {}),
            ...(g.currentPartition ? {
              currentPartition: g.currentPartition,
              currentScores: g.currentScores,
              currentDescriptionLength: g.currentDescriptionLength,
              currentNumGroups: g.currentNumGroups,
            } : {}),
            ...(g.bestPartition ? {
              bestPartition: g.bestPartition,
              bestScores: g.bestScores,
              bestDescriptionLength: g.bestDescriptionLength,
              bestNumGroups: g.bestNumGroups,
              samplesSoFar: g.samplesSoFar,
            } : {}),
          });
        }
      } else if (msg.type === "result") {
        pending.delete(msg.id);
        p.resolve(msg.result);
      } else if (msg.type === "error") {
        pending.delete(msg.id);
        p.reject(new Error(msg.message));
      }
    });
  });
  await ready;

  return {
    /**
     * Fit the community_hierarchy model to a directed network.
     * @param wins    directed win edges: [[u, v], ...] or {from, to, weight?};
     *                [u, v] means u beats v (u ranks above v)
     * @param draws    undirected draw edges: [[u, v], ...] or {from, to, weight?}
     *                pass [] or null for no draws
     * @param options { num_nodes?, num_groups?, num_groups_fixed?, assortative?,
     *                  merge_split_enabled?, num_warmup?, num_samples?,
     *                  sweeps_per_sample?, seed?, degree_correction_mode?,
     *                  weighted_sbm?, independent_coupling?, variation_in?,
     *                  variation_out?,
     *                  initialPartition?: Int32Array, initialScores?: Float64Array }
     *                (defaults and differences from the Python fit(): see README.md)
     * @param hooks   { onProgress({burnDone, burnTotal, samplesDone, samplesTotal,
     *                              fraction, currentPartition?, currentScores?,
     *                              bestPartition?, bestScores?, ...}) }
     * @returns {{id: number, result: Promise<object>, cancel: () => void}}
     */
    fit(wins, draws, options = {}, hooks = {}) {
      const { num_nodes, initialPartition, initialScores, ...rest } = options;
      const { from: winsFrom, to: winsTo, weight: winsWeight } = normalizeEdges(wins, "wins");
      const { from: drawsFrom, to: drawsTo, weight: drawsWeight } = normalizeEdges(draws || [], "draws");

      let n = num_nodes;
      if (n === undefined) {
        n = 0;
        for (let i = 0; i < winsFrom.length; i++) n = Math.max(n, winsFrom[i] + 1, winsTo[i] + 1);
        for (let i = 0; i < drawsFrom.length; i++) n = Math.max(n, drawsFrom[i] + 1, drawsTo[i] + 1);
      }
      if (!Number.isInteger(n) || n < 1) throw new RangeError("num_nodes must be a positive integer");
      checkRange("wins", winsFrom, winsTo, n);
      checkRange("draws", drawsFrom, drawsTo, n);
      for (const [key, min] of [["num_samples", 0], ["num_warmup", 0], ["sweeps_per_sample", 1]]) {
        const v = rest[key];
        if (v !== undefined && (!Number.isInteger(v) || v < min))
          throw new RangeError(`${key} must be an integer >= ${min}`);
      }

      // weighted_sbm unset: on exactly when a weight other than 1 is present, as in
      // the Python and R fit().
      if (rest.weighted_sbm === undefined || rest.weighted_sbm === null) {
        const hasWeights = (w) => w !== null && w.some((x) => x !== 1);
        rest.weighted_sbm = hasWeights(winsWeight) || hasWeights(drawsWeight) ? 1 : 0;
      }

      const job = {
        numNodes: n,
        winsFrom, winsTo, winsWeight,
        drawsFrom, drawsTo, drawsWeight,
        initialPartition: initialPartition ? Int32Array.from(initialPartition) : null,
        initialScores:    initialScores    ? Float64Array.from(initialScores)  : null,
        options: rest,
      };

      const id = nextId++;
      const result = new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject, onProgress: hooks.onProgress });
      });

      const transfer = [winsFrom.buffer, winsTo.buffer];
      if (winsWeight) transfer.push(winsWeight.buffer);
      if (drawsFrom.length) { transfer.push(drawsFrom.buffer, drawsTo.buffer); }
      if (drawsWeight) transfer.push(drawsWeight.buffer);

      worker.post({ type: "fit", id, job }, transfer);
      return { id, result, cancel: () => worker.post({ type: "cancel", id }) };
    },

    /** Stop the worker.  Pending fits are rejected. */
    terminate() {
      worker.terminate();
      for (const p of pending.values()) p.reject(new Error("community_hierarchy worker terminated"));
      pending.clear();
    },
  };
}
