// Запуск модели прямо на устройстве (без сервера и интернета)
function createBot(M) {
  const bin = atob(M.weights), u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const all = new Float32Array(u8.buffer), P = {};
  for (const [k, [off, sh]] of Object.entries(M.meta)) P[k] = all.subarray(off, off + sh.reduce((a, b) => a * b, 1));
  const D = M.dim, H = D / M.heads, V = M.itos.length;
  const stoi = new Map(M.itos.map((w, i) => [w, i]));

  const lin = (x, W, out, b) => {
    const r = new Float32Array(out);
    for (let i = 0; i < x.length; i++) { const v = x[i]; for (let j = 0; j < out; j++) r[j] += v * W[i * out + j]; }
    if (b) for (let j = 0; j < out; j++) r[j] += b[j];
    return r;
  };
  const norm = (x, g, b) => {
    let m = 0, s = 0; for (const v of x) m += v; m /= x.length;
    for (const v of x) s += (v - m) ** 2; s = Math.sqrt(s / x.length + 1e-5);
    return x.map((v, i) => (v - m) / s * g[i] + b[i]);
  };

  function forward(ids) {
    let h = ids.map((id, t) => Float32Array.from({ length: D }, (_, i) => P.tok[id * D + i] + P.pos[t * D + i]));
    for (let l = 0; l < M.layers; l++) {
      const qkv = h.map(x => lin(norm(x, P[l + "n1g"], P[l + "n1b"]), P[l + "qkv"], 3 * D));
      h = h.map((x, t) => {
        const o = new Float32Array(D);
        for (let n = 0; n < M.heads; n++) {
          const s = [];
          for (let u = 0; u <= t; u++) { let d = 0; for (let i = 0; i < H; i++) d += qkv[t][n * H + i] * qkv[u][D + n * H + i]; s.push(d / Math.sqrt(H)); }
          const mx = Math.max(...s), e = s.map(v => Math.exp(v - mx)), z = e.reduce((a, b) => a + b);
          for (let u = 0; u <= t; u++) for (let i = 0; i < H; i++) o[n * H + i] += e[u] / z * qkv[u][2 * D + n * H + i];
        }
        const a = lin(o, P[l + "out"], D);
        return x.map((v, i) => v + a[i]);
      });
      h = h.map(x => {
        const r = lin(norm(x, P[l + "n2g"], P[l + "n2b"]), P[l + "f1"], 4 * D, P[l + "b1"]).map(v => Math.max(v, 0));
        const f = lin(r, P[l + "f2"], D, P[l + "b2"]);
        return x.map((v, i) => v + f[i]);
      });
    }
    const f = norm(h[h.length - 1], P.lnf_g, P.lnf_b);
    const out = new Float32Array(V);
    for (let w = 0; w < V; w++) for (let i = 0; i < D; i++) out[w] += f[i] * P.tok[w * D + i];
    return out;
  }

  const tokenize = s => s.toLowerCase().replace(/ё/g, "е").match(/[a-zа-я0-9]+|[.,!?:]/g) || [];

  // исправление мелких опечаток: ищем слово из словаря, отличающееся на одну букву
  function fix(w) {
    if (stoi.has(w) || w.length < 4) return w;
    const near = (a, b) => {
      if (Math.abs(a.length - b.length) > 1) return false;
      let i = 0; while (i < a.length && a[i] === b[i]) i++;
      return a.slice(i + 1) === b.slice(i + 1) || a.slice(i) === b.slice(i + 1) || a.slice(i + 1) === b.slice(i);
    };
    return M.itos.find(v => near(w, v)) || w;
  }

  return function reply(text) {
    const words = tokenize(text).map(fix).slice(0, 30);
    const real = words.filter(w => /[a-zа-я0-9]/.test(w));
    const known = real.filter(w => stoi.has(w));
    if (!real.length || known.length / real.length < 0.6)
      return "я пока не знаю таких слов. я еще маленькая модель, попробуй спросить проще.";
    const ids = [1, ...words.filter(w => stoi.has(w)).map(w => stoi.get(w)), 2], out = [];
    while (out.length < 40 && ids.length < M.ctx) {
      const lg = forward(ids);
      const top = Array.from(lg, (v, i) => [v, i]).filter(p => p[1] > 2 && p[1] !== 4).sort((a, b) => b[0] - a[0]).slice(0, 5);
      const e = top.map(p => Math.exp((p[0] - top[0][0]) / 0.7));
      let r = Math.random() * e.reduce((a, b) => a + b), k = 0;
      while ((r -= e[k]) > 0) k++;
      if (top[k][1] === 3) break;
      ids.push(top[k][1]); out.push(M.itos[top[k][1]]);
    }
    return out.join(" ").replace(/ ([.,!?:])/g, "$1").replace(/(^|[.!?] )([a-zа-я])/g, (m, a, b) => a + b.toUpperCase()) || "...";
  };
}
if (typeof module !== "undefined") module.exports = createBot;
