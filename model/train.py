"""ГоршокAI: посимвольная языковая модель (маленький GPT), обучаемая с нуля.
Веса стартуют случайными. Никаких готовых моделей и API.
Данные: русская Википедия (CC BY-SA) и диалоги из папки data."""
import base64, json, math, os, random, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data"))
from dialogs import D

CTX, DIM, HEADS, LAYERS, BATCH = 256, 256, 8, 6, 32
MINUTES = float(os.environ.get("TRAIN_MINUTES", 300))
CHARS = ["\0", "\n", " "] + list("абвгдежзийклмнопрстуфхцчшщъыьэюяАБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
         "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?:;-—()«»\"'+=*/%")
STOI = {c: i for i, c in enumerate(CHARS)}
random.seed(1); torch.manual_seed(1)

def encode(s):
    s = s.replace("ё", "е").replace("Ё", "Е").replace("–", "—")
    return [STOI[c] for c in s if c in STOI]

# ---------- диалоги ----------
pairs = [(q, a) for qs, a in D for q in qs]
lines = [l.strip() for l in open(os.path.join(ROOT, "data", "my_text.txt"), encoding="utf-8") if l.strip()]
pairs += [(a, [b]) for a, b in zip(lines, lines[1:])]
math_pairs = []
for _ in range(1500):
    a, b = random.randint(0, 50), random.randint(0, 50)
    math_pairs.append((f"сколько будет {a} + {b}", [f"будет {a+b}."]))

def cap(s): return s[:1].upper() + s[1:]

def dialog_window():
    s = ""
    while len(s) <= CTX:
        q, ans = random.choice(math_pairs if random.random() < 0.1 else pairs)
        if random.random() < 0.4: q = cap(q)
        if random.random() < 0.4 and q[-1] not in "?!.": q += random.choice("?!.")
        s += f"В: {q}\nО: {cap(random.choice(ans))}\n\n"
    return encode(s)[:CTX + 1]

def load_wiki():
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    repo = "wikimedia/wikipedia"
    name = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith("20231101.ru/"))[0]
    pf = pq.ParquetFile(hf_hub_download(repo, name, repo_type="dataset"))
    out, total = [], 0
    for b in pf.iter_batches(batch_size=500, columns=["text"]):
        t = np.array(encode("\n\n".join(b.column(0).to_pylist())), np.uint8)
        out.append(t); total += len(t)
        if total > 300_000_000: break
    data = np.concatenate(out)
    print(f"Википедия: {len(data):,} символов", flush=True)
    return torch.from_numpy(data)

def batch(wiki):
    rows = []
    for _ in range(BATCH):
        if random.random() < 0.25:
            rows.append(torch.tensor(dialog_window()))
        else:
            i = random.randrange(len(wiki) - CTX - 1)
            rows.append(wiki[i:i + CTX + 1].long())
    r = torch.stack(rows)
    return r[:, :-1], r[:, 1:]

# ---------- модель ----------
class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.n1, s.n2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        s.qkv, s.out = nn.Linear(DIM, 3 * DIM), nn.Linear(DIM, DIM)
        s.f1, s.f2 = nn.Linear(DIM, 4 * DIM), nn.Linear(4 * DIM, DIM)
    def forward(s, x):
        B, T, _ = x.shape
        q, k, v = (t.view(B, T, HEADS, -1).transpose(1, 2) for t in s.qkv(s.n1(x)).chunk(3, -1))
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.out(o.transpose(1, 2).reshape(B, T, DIM))
        return x + s.f2(F.relu(s.f1(s.n2(x))))

class GPT(nn.Module):
    def __init__(s):
        super().__init__()
        s.tok, s.pos = nn.Embedding(len(CHARS), DIM), nn.Embedding(CTX, DIM)
        s.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        s.nf = nn.LayerNorm(DIM)
        for m in s.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear): nn.init.zeros_(m.bias)
    def forward(s, x):
        h = s.tok(x) + s.pos.weight[:x.shape[1]]
        for b in s.blocks: h = b(h)
        return s.nf(h) @ s.tok.weight.T

def export(model):
    meta, blob, off = {}, [], 0
    with torch.no_grad():
        for k, p in model.named_parameters():
            scale = max(p.abs().max().item(), 1e-8) / 32767
            q = (p / scale).round().to(torch.int16)
            p.copy_(q.float() * scale)  # модель в Python = модель в приложении
            meta[k] = [off, p.numel(), scale]; off += p.numel(); blob.append(q.numpy().ravel())
    j = {"chars": CHARS, "ctx": CTX, "dim": DIM, "heads": HEADS, "layers": LAYERS, "meta": meta,
         "weights": base64.b64encode(np.concatenate(blob).astype("<i2").tobytes()).decode()}
    with open(os.path.join(ROOT, "web", "model.js"), "w", encoding="utf-8") as f:
        f.write("const MODEL=" + json.dumps(j, ensure_ascii=False) + ";\n")
    # эталон для проверки, что приложение считает так же
    ids = encode("В: привет\nО:")
    with torch.no_grad(): ref = model(torch.tensor([ids]))[0, -1].tolist()
    json.dump({"ids": ids, "logits": ref}, open(os.path.join(ROOT, "model", "ref.json"), "w"))

@torch.no_grad()
def answer(model, q):
    ids = encode(f"В: {q}\nО:"); start = len(ids)
    while len(ids) < CTX:
        lg = model(torch.tensor([ids]))[0, -1]
        n = int(lg.argmax())
        if n == 1: break
        ids.append(n)
    return "".join(CHARS[i] for i in ids[start:]).strip()

def main():
    wiki = load_wiki()
    model = GPT()
    print(f"параметров: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05, betas=(0.9, 0.95))
    t0, it = time.time(), 0
    while (frac := (time.time() - t0) / (MINUTES * 60)) < 1:
        it += 1
        for g in opt.param_groups:
            g["lr"] = 6e-4 * min(1, it / 200) * (0.1 + 0.45 * (1 + math.cos(math.pi * frac)))
        x, y = batch(wiki)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if it % 200 == 0 or it == 1:
            print(f"шаг {it}  {frac:.0%}  ошибка {loss.item():.3f}  прочитано {it*BATCH*CTX:,} символов", flush=True)
        if it % 2000 == 0:
            print("  проба:", answer(model, "что такое солнце"), flush=True)
    model.eval(); export(model)
    for q in ["привет", "как дела", "кто ты", "что такое солнце", "расскажи про космос", "почему небо голубое"]:
        print(q, "->", answer(model, q))

if __name__ == "__main__": main()
