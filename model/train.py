"""Языковая модель ГорчокAI: маленький трансформер, написанный с нуля на numpy.
Никаких готовых моделей и API. Прямой и обратный проход написаны вручную."""
import base64, json, os, re, sys, random
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data"))
from dialogs import D

random.seed(1); rng = np.random.default_rng(1)
CTX, DIM, HEADS, LAYERS = 48, 96, 4, 2
STEPS = int(os.environ.get("STEPS", 3500))
BATCH = 32

def tok(s):
    return re.findall(r"[a-zа-я0-9]+|[.,!?:]", s.lower().replace("ё", "е"))

# ---------- данные ----------
pairs = [(tok(q), [tok(a) for a in ans]) for qs, ans in D for q in qs]
user_lines = [tok(l) for l in open(os.path.join(ROOT, "data", "my_text.txt"), encoding="utf-8") if tok(l)]
# строки пользователя: каждая следующая строка считается ответом на предыдущую
pairs += [(a, [b]) for a, b in zip(user_lines, user_lines[1:])]

words = sorted({w for q, ans in pairs for s in [q] + ans for w in s})
itos = ["<pad>", "<q>", "<a>", "<end>", "<unk>"] + words
stoi = {w: i for i, w in enumerate(itos)}
V = len(itos)

def sample():
    s = []
    for _ in range(random.choice([1, 1, 2])):
        q, ans = random.choice(pairs)
        q = [w for w in q]
        if random.random() < 0.3: q = q + [random.choice("?!.")]
        s += ["<q>"] + q + ["<a>"] + random.choice(ans) + ["<end>"]
    return [stoi[w] for w in s][-(CTX + 1):]

def batch():
    x = np.zeros((BATCH, CTX), int); y = np.full((BATCH, CTX), -1)
    for i in range(BATCH):
        s = sample()
        x[i, :len(s) - 1] = s[:-1]; y[i, :len(s) - 1] = s[1:]
    n = max(int((y >= 0).sum(1).max()), 1)
    return x[:, :n], y[:, :n]

# ---------- параметры ----------
def init(*shape, s=0.02): return (rng.standard_normal(shape) * s).astype(np.float32)
P = {"tok": init(V, DIM), "pos": init(CTX, DIM), "lnf_g": np.ones(DIM, np.float32), "lnf_b": init(DIM, s=0)}
for l in range(LAYERS):
    for k, sh in {"qkv": (DIM, 3*DIM), "out": (DIM, DIM), "f1": (DIM, 4*DIM), "f2": (4*DIM, DIM)}.items():
        P[f"{l}{k}"] = init(*sh)
    for k in ("b1", "b2"): P[f"{l}{k}"] = np.zeros(4*DIM if k == "b1" else DIM, np.float32)
    for k in ("n1", "n2"):
        P[f"{l}{k}g"] = np.ones(DIM, np.float32); P[f"{l}{k}b"] = np.zeros(DIM, np.float32)

def ln(x, g, b):
    mu = x.mean(-1, keepdims=True); sd = np.sqrt(x.var(-1, keepdims=True) + 1e-5)
    h = (x - mu) / sd
    return h * g + b, (h, sd, g)

def ln_back(d, c, G, gk, bk):
    h, sd, g = c
    G[gk] = (d * h).sum((0, 1)); G[bk] = d.sum((0, 1))
    d = d * g
    return (d - d.mean(-1, keepdims=True) - h * (d * h).mean(-1, keepdims=True)) / sd

def lin_grad(x, d): return x.reshape(-1, x.shape[-1]).T @ d.reshape(-1, d.shape[-1])

def step(x, y):
    B, T = x.shape; H = DIM // HEADS
    mask = np.triu(np.full((T, T), -1e9, np.float32), 1)
    h = P["tok"][x] + P["pos"][:T]
    caches = []
    for l in range(LAYERS):
        n1, c1 = ln(h, P[f"{l}n1g"], P[f"{l}n1b"])
        qkv = (n1 @ P[f"{l}qkv"]).reshape(B, T, 3, HEADS, H).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv
        s = q @ k.swapaxes(-1, -2) / np.float32(np.sqrt(H)) + mask
        s -= s.max(-1, keepdims=True); p = np.exp(s); p /= p.sum(-1, keepdims=True)
        o = (p @ v).transpose(0, 2, 1, 3).reshape(B, T, DIM)
        h = h + o @ P[f"{l}out"]
        n2, c2 = ln(h, P[f"{l}n2g"], P[f"{l}n2b"])
        u = n2 @ P[f"{l}f1"] + P[f"{l}b1"]
        r = np.maximum(u, 0)
        h = h + r @ P[f"{l}f2"] + P[f"{l}b2"]
        caches.append((c1, n1, q, k, v, p, o, c2, n2, u, r))
    f, cf = ln(h, P["lnf_g"], P["lnf_b"])
    logits = f @ P["tok"].T
    logits -= logits.max(-1, keepdims=True)
    pr = np.exp(logits); pr /= pr.sum(-1, keepdims=True)
    m = y >= 0; N = m.sum()
    bi, ti = np.nonzero(m)
    loss = -np.log(pr[bi, ti, y[bi, ti]] + 1e-9).mean()
    # обратный проход
    G = {}
    d = pr * m[..., None]; d[bi, ti, y[bi, ti]] -= 1; d /= N
    G["tok"] = lin_grad(f, d).T
    d = ln_back(d @ P["tok"], cf, G, "lnf_g", "lnf_b")
    for l in reversed(range(LAYERS)):
        c1, n1, q, k, v, p, o, c2, n2, u, r = caches[l]
        G[f"{l}f2"] = lin_grad(r, d); G[f"{l}b2"] = d.sum((0, 1))
        du = (d @ P[f"{l}f2"].T) * (u > 0)
        G[f"{l}f1"] = lin_grad(n2, du); G[f"{l}b1"] = du.sum((0, 1))
        d = d + ln_back(du @ P[f"{l}f1"].T, c2, G, f"{l}n2g", f"{l}n2b")
        G[f"{l}out"] = lin_grad(o, d)
        do = (d @ P[f"{l}out"].T).reshape(B, T, HEADS, H).transpose(0, 2, 1, 3)
        dp = do @ v.swapaxes(-1, -2)
        dv = p.swapaxes(-1, -2) @ do
        ds = p * (dp - (dp * p).sum(-1, keepdims=True)) / np.float32(np.sqrt(H))
        dq = ds @ k; dk = ds.swapaxes(-1, -2) @ q
        dqkv = np.stack([dq, dk, dv]).transpose(1, 3, 0, 2, 4).reshape(B, T, 3*DIM)
        G[f"{l}qkv"] = lin_grad(n1, dqkv)
        d = d + ln_back(dqkv @ P[f"{l}qkv"].T, c1, G, f"{l}n1g", f"{l}n1b")
    np.add.at(G["tok"], x, d)
    G["pos"] = np.zeros_like(P["pos"]); G["pos"][:T] = d.sum(0)
    return loss, G

def main():
    print(f"пар: {len(pairs)}, слов в словаре: {V}, параметров: {sum(v.size for v in P.values())}")
    M = {k: np.zeros_like(v) for k, v in P.items()}; S = {k: np.zeros_like(v) for k, v in P.items()}
    for it in range(1, STEPS + 1):
        loss, G = step(*batch())
        norm = np.sqrt(sum((g*g).sum() for g in G.values()))
        clip = min(1.0, 1.0 / (norm + 1e-6))
        lr = 3e-3 * min(1, it/100) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * it / STEPS)))
        for k in P:
            g = G[k] * clip
            M[k] = 0.9*M[k] + 0.1*g; S[k] = 0.99*S[k] + 0.01*g*g
            P[k] -= (lr * (M[k]/(1-0.9**it)) / (np.sqrt(S[k]/(1-0.99**it)) + 1e-8)).astype(np.float32)
        if it % 250 == 0 or it == 1: print(f"шаг {it}/{STEPS}  ошибка {loss:.3f}", flush=True)
    export()

def export():
    blob, meta, off = [], {}, 0
    for k, v in P.items():
        meta[k] = [off, list(v.shape)]; off += v.size; blob.append(v.astype("<f4").ravel())
    j = {"itos": itos, "ctx": CTX, "dim": DIM, "heads": HEADS, "layers": LAYERS, "meta": meta,
         "weights": base64.b64encode(np.concatenate(blob).tobytes()).decode()}
    with open(os.path.join(ROOT, "web", "model.js"), "w", encoding="utf-8") as f:
        f.write("const MODEL=" + json.dumps(j, ensure_ascii=False) + ";\n")
    print("модель сохранена в web/model.js")

if __name__ == "__main__": main()
