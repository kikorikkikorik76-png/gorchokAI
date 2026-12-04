"""ГоршокAI: посимвольная языковая модель (маленький GPT), обучаемая с нуля.
Веса стартуют случайными. Никаких готовых моделей и API.
Данные: диалоги d0rj/ru-instruct (Apache-2.0) и Den4ikAI/russian_dialogues (MIT),
русская Википедия (CC BY-SA) и диалоги из папки data."""
import base64, json, math, os, random, re, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data"))
from dialogs import D

CTX, DIM, HEADS, LAYERS, BATCH = 256, 256, 8, 6, 32
MINUTES = float(os.environ.get("TRAIN_MINUTES", 305))
STAGE, STAGES = int(os.environ.get("STAGE", 1)), int(os.environ.get("STAGES", 1))
CKPT = os.path.join(ROOT, "checkpoint.pt")
CHARS = ["\0", "\n", " "] + list("абвгдежзийклмнопрстуфхцчшщъыьэюяАБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
         "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?:;-—()«»\"'+=*/%")
STOI = {c: i for i, c in enumerate(CHARS)}
random.seed(STAGE); torch.manual_seed(STAGE)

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

def hf_files(repo, test):
    from huggingface_hub import HfApi
    return sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if test(f))

def hf_get(repo, name):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name, repo_type="dataset")

def load_wiki():
    import pyarrow.parquet as pq
    repo = "wikimedia/wikipedia"
    name = hf_files(repo, lambda f: f.startswith("20231101.ru/"))[0]
    out, total = [], 0
    for b in pq.ParquetFile(hf_get(repo, name)).iter_batches(batch_size=500, columns=["text"]):
        t = np.array(encode("\n\n".join(b.column(0).to_pylist())), np.uint8)
        out.append(t); total += len(t)
        if total > 60_000_000: break
    return np.concatenate(out)

BAD = re.compile(r"(\bху[йеяи]|пизд|\bеба|\bебл|\bбля|\bсук[аи]\b|пидор|мудак|гандон|шлюх|порн|\bсекс|http|@)", re.I)

def block(turns):
    """turns: список пар (вопрос, ответ) -> один разговор"""
    return "".join(f"В: {q}\nО: {a}\n" for q, a in turns) + "\n"

def clean(s): return " ".join(str(s).split())

class Corpus:
    """Много разговоров подряд в одном массиве + места, где каждый начинается."""
    def __init__(s, texts, limit):
        buf, starts = bytearray(), []
        for x in texts:
            starts.append(len(buf)); buf += bytes(encode(x))
            if len(buf) > limit: break
        s.data = np.frombuffer(bytes(buf), np.uint8)
        s.starts = [i for i in starts if i < len(s.data) - CTX - 1]
        assert s.starts, "пустой набор данных"
        print(f"  разговоров: {len(starts):,}, символов: {len(buf):,}", flush=True)
    def window(s):
        i = random.choice(s.starts)
        return s.data[i:i + CTX + 1]

def instruct_texts():
    import pyarrow.parquet as pq
    repo = "d0rj/ru-instruct"
    shown = False
    for name in hf_files(repo, lambda f: f.endswith(".parquet") and "train" in f):
        for b in pq.ParquetFile(hf_get(repo, name)).iter_batches(batch_size=1000, columns=["conversations"]):
            for conv in b.column(0).to_pylist():
                if not shown: print("  пример:", str(conv)[:300]); shown = True
                turns, q = [], None
                for m in conv:
                    role, text = m["role"].lower(), clean(m["content"])
                    if role in ("user", "human"): q = text
                    elif role in ("assistant", "bot", "gpt") and q:
                        turns.append((q, text)); q = None
                # только то, что помещается в память модели
                if turns and len(block(turns[:1])) <= CTX and not BAD.search(block(turns[:1])):
                    while len(block(turns)) > CTX: turns.pop()
                    if not BAD.search(block(turns)): yield block(turns)

def chat_texts():
    shown = False
    with open(hf_get("Den4ikAI/russian_dialogues", "dataset.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not shown: print("  пример:", line[:300]); shown = True
            if str(r.get("relevance", 1)) != "1": continue
            q, a = r.get("question"), r.get("answer")
            if isinstance(q, list): q = q[-1] if q else ""
            if not q or not a: continue
            x = block([(clean(q), clean(a))])
            if len(x) <= 200 and not BAD.search(x): yield x

NAMES = "Саша Маша Дима Аня Максим Катя Артем Даша Иван Настя Никита Лера Кирилл Полина Егор Соня Миша Оля Паша Юля Влад Ксюша Глеб Вика Тимур Алиса Рома Женя".split()

def memory_window():
    s = ""
    while len(s) <= CTX:
        n = random.choice(NAMES) if random.random() < 0.6 else cap("".join(random.choice("бвгдклмнпрст") + random.choice("аеиоу") for _ in range(random.randint(2, 3))))
        intro = (random.choice(["Меня зовут", "меня зовут", "Мое имя", "Я"]) + " " + n, f"Приятно познакомиться, {n}!")
        ask = (random.choice(["Как меня зовут?", "а меня как зовут", "А меня как зовут?", "Ты знаешь кто я?", "кто я"]), f"Тебя зовут {n}.")
        if random.random() < 0.15:
            s += block([(ask[0], "Пока не знаю. Скажи, как тебя зовут?"), intro])
        else:
            mid = [(q, cap(random.choice(a))) for q, a in random.sample(pairs, random.randint(0, 1))]
            s += block([intro] + mid + [ask])
    return encode(s)[:CTX + 1]

def load_data():
    print("диалоги ru-instruct:", flush=True); instr = Corpus(instruct_texts(), 100_000_000)
    print("диалоги russian_dialogues:", flush=True); chat = Corpus(chat_texts(), 100_000_000)
    print("Википедия:", flush=True); wiki = load_wiki()
    print(f"  символов: {len(wiki):,}", flush=True)
    return instr, chat, wiki

def batch(data):
    instr, chat, wiki = data
    rows = []
    for _ in range(BATCH):
        r = random.random()
        if r < 0.35: w = instr.window()
        elif r < 0.75: w = chat.window()
        elif r < 0.95:
            i = random.randrange(len(wiki) - CTX - 1); w = wiki[i:i + CTX + 1]
        elif r < 0.98: w = memory_window()
        else: w = dialog_window()
        rows.append(torch.tensor(np.asarray(w, np.int64)))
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
    data = load_data()
    model = GPT()
    print(f"параметров: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05, betas=(0.9, 0.95))
    it = 0
    if STAGE > 1:
        c = torch.load(CKPT); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); it = c["it"]
    t0, first = time.time(), it
    while (local := (time.time() - t0) / (MINUTES * 60)) < 1:
        it += 1
        frac = (STAGE - 1 + local) / STAGES
        for g in opt.param_groups:
            g["lr"] = 6e-4 * min(1, it / 200) * (0.1 + 0.45 * (1 + math.cos(math.pi * frac)))
        x, y = batch(data)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if it % 200 == 0 or it == first + 1:
            print(f"этап {STAGE}/{STAGES} шаг {it} {local:.0%} ошибка {loss.item():.3f} прочитано {it*BATCH*CTX:,} символов", flush=True)
        if it % 1000 == 0:
            for q in ["Привет", "Что такое солнце?"]: print("  проба:", q, "->", answer(model, q), flush=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "it": it}, CKPT)
    model.eval(); export(model)
    for q in ["Привет", "Здарова", "Как дела?", "Ты кто?", "Что такое солнце?", "Что ты любишь?", "Почему небо голубое?", "Посоветуй фильм"]:
        print(q, "->", answer(model, q))

if __name__ == "__main__": main()
