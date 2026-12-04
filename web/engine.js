// Модель ГоршокAI работает прямо на устройстве и предсказывает ответ по одному символу
function createBot(M) {
  const bin = atob(M.weights), u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const q16 = new Int16Array(u8.buffer), P = {};
  for (const [k, [off, n, sc]] of Object.entries(M.meta)) P[k] = Float32Array.from(q16.subarray(off, off + n), v => v * sc);
  const D = M.dim, H = D / M.heads, V = M.chars.length;
  const stoi = new Map(M.chars.map((c, i) => [c, i]));
  const encode = s => Array.from(s.replace(/ё/g, "е").replace(/Ё/g, "Е")).filter(c => stoi.has(c)).map(c => stoi.get(c));

  function lin(x, name) {
    const W = P[name + ".weight"], b = P[name + ".bias"], n = x.length, r = Float32Array.from(b);
    for (let j = 0, o = 0; j < r.length; j++, o += n) { let s = 0; for (let i = 0; i < n; i++) s += W[o + i] * x[i]; r[j] += s; }
    return r;
  }
  function norm(x, name) {
    const g = P[name + ".weight"], b = P[name + ".bias"];
    let m = 0, s = 0; for (const v of x) m += v; m /= x.length;
    for (const v of x) s += (v - m) ** 2; s = Math.sqrt(s / x.length + 1e-5);
    return x.map((v, i) => (v - m) / s * g[i] + b[i]);
  }
  // один шаг: новый символ + память о предыдущих (кэш)
  function step(id, cache) {
    const t = cache.n++;
    let h = Float32Array.from({ length: D }, (_, i) => P["tok.weight"][id * D + i] + P["pos.weight"][t * D + i]);
    for (let l = 0; l < M.layers; l++) {
      const p = "blocks." + l + ".", qkv = lin(norm(h, p + "n1"), p + "qkv");
      const past = cache.l[l] || (cache.l[l] = []);
      past[t] = qkv;
      const o = new Float32Array(D), s = new Float64Array(t + 1);
      for (let a = 0; a < D; a += H) {
        let mx = -Infinity, z = 0;
        for (let u = 0; u <= t; u++) { let d = 0; for (let i = a; i < a + H; i++) d += qkv[i] * past[u][D + i]; s[u] = d / Math.sqrt(H); if (s[u] > mx) mx = s[u]; }
        for (let u = 0; u <= t; u++) { s[u] = Math.exp(s[u] - mx); z += s[u]; }
        for (let u = 0; u <= t; u++) { const w = s[u] / z, v = past[u]; for (let i = a; i < a + H; i++) o[i] += w * v[2 * D + i]; }
      }
      const att = lin(o, p + "out"); h = h.map((v, i) => v + att[i]);
      const f = lin(lin(norm(h, p + "n2"), p + "f1").map(v => v > 0 ? v : 0), p + "f2"); h = h.map((v, i) => v + f[i]);
    }
    return norm(h, "nf");
  }
  function logits(h) {
    const E = P["tok.weight"], r = new Float32Array(V);
    for (let c = 0; c < V; c++) { let s = 0; for (let i = 0; i < D; i++) s += E[c * D + i] * h[i]; r[c] = s; }
    return r;
  }
  const pause = () => new Promise(r => setTimeout(r));

  async function variant(prompt, temp, progress) {
    const cache = { n: 0, l: [] }; let h, out = "", score = 0, count = 0;
    for (const id of prompt) { h = step(id, cache); if (cache.n % 4 === 0) await pause(); }
    while (cache.n < M.ctx && count < 140) {
      const lg = logits(h); let mx = -Infinity; for (const v of lg) if (v > mx) mx = v;
      const all = Array.from(lg, v => Math.exp(v - mx)), z = all.reduce((a, b) => a + b);
      const top = Array.from(lg, (v, i) => [v, i]).filter(x => x[1] > 0).sort((a, b) => b[0] - a[0]).slice(0, 20);
      const e = top.map(x => Math.exp((x[0] - mx) / temp));
      let r = Math.random() * e.reduce((a, b) => a + b), k = 0;
      while (k < top.length - 1 && (r -= e[k]) > 0) k++;
      const id = top[k][1];
      score += Math.log(all[id] / z + 1e-12); count++;
      if (id === 1) break;
      out += M.chars[id]; h = step(id, cache);
      if (count % 3 === 0) { progress(); await pause(); }
    }
    return { text: out.trim(), score: score / Math.max(count, 1) };
  }

  // «обдумывание»: модель придумывает несколько вариантов и выбирает самый уверенный
  async function reply(text, progress = () => {}, history = []) {
    const short = (s, n) => s.replace(/\s+/g, " ").trim().slice(0, n);
    let ctx = "В: " + short(text, 90) + "\nО:";
    // память разговора: добавляем прошлые реплики, пока помещаются
    for (let i = history.length - 1; i >= 0; i--) {
      const turn = "В: " + short(history[i][0], 90) + "\nО: " + short(history[i][1], 140) + "\n";
      if (turn.length + ctx.length > 130) break;
      ctx = turn + ctx;
    }
    const prompt = encode(ctx);
    let best = null;
    for (const [n, temp] of [0.35, 0.6, 0.75].entries()) {
      const v = await variant(prompt, temp, () => progress(n + 1));
      if (v.text && (!best || v.score > best.score)) best = v;
    }
    return best ? best.text : "Не знаю, что ответить.";
  }
  reply.check = ids => { const c = { n: 0, l: [] }; let h; for (const i of ids) h = step(i, c); return logits(h); };
  return reply;
}
if (typeof module !== "undefined") module.exports = createBot;
