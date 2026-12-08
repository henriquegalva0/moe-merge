from itertools import combinations
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = 'neuralmind/bert-base-portuguese-cased'
FAMILIA = 'bert'
SEED = 0
FP16 = True
DEV = 'cuda'
DOMINIOS = ['b2w', 'apps', 'movies']

df = pd.read_csv('data/main/concatenated.csv', low_memory=False).dropna(subset=['review_text', 'polarity'])
D = {d: df[df['dataset'].str.contains(d, case=False)].drop_duplicates('review_text')
        .groupby('polarity').sample(13500, random_state=0).sample(frac=1, random_state=0)
        .astype({'polarity': int}).reset_index(drop=True)
     for d in DOMINIOS}
treino = {d: D[d].iloc[:20000] for d in DOMINIOS}
val = {d: D[d].iloc[20000:22000] for d in DOMINIOS}

tok = AutoTokenizer.from_pretrained(BASE)


def lote(textos):
    return tok(list(textos), truncation=True, max_length=128, padding=True, return_tensors='pt').to(DEV)


def carregar():
    torch.manual_seed(SEED)
    # dtype explícito: no Transformers 5, o mDeBERTa viria em fp16 (como foi salvo) e o treino daria NaN.
    return AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2, dtype=torch.float32)


def treinar(dados, fp16=FP16):
    model = carregar().to(DEV).train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=fp16)
    for _ in range(3):
        dados = dados.iloc[torch.randperm(len(dados)).numpy()]
        for i in range(0, len(dados), 32):
            b = dados.iloc[i:i + 32]
            with torch.autocast(DEV, dtype=torch.float16, enabled=fp16):
                loss = model(**lote(b.review_text), labels=torch.tensor(b.polarity.values, device=DEV)).loss
            if loss.isnan():
                assert fp16, 'loss NaN sem fp16'
                return None
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
    return {k: v.cpu() for k, v in model.state_dict().items()}


@torch.no_grad()
def macro_f1(model, dados):
    pred = [p for i in range(0, len(dados), 32)
            for p in model(**lote(dados.review_text.iloc[i:i + 32])).logits.argmax(-1).tolist()]
    return f1_score(dados.polarity, pred, average='macro')


def ffn(k, i):
    return k.startswith((f'bert.encoder.layer.{i}.intermediate.', f'bert.encoder.layer.{i}.output.dense.'))


def tarefa(pesos, i):
    return torch.cat([(pesos[k] - base[k]).flatten() for k in base if ffn(k, i)])


base = carregar().state_dict()
pasta = Path(f'especialistas/{FAMILIA}/seed{SEED}')
pasta.mkdir(parents=True, exist_ok=True)
E = {}
for d in DOMINIOS:
    E[d] = treinar(treino[d]) or treinar(treino[d], False)
    torch.save({k: v.half() for k, v in E[d].items()}, pasta / f'{d}.pt')

conflito = [sum(1 - torch.cosine_similarity(tarefa(E[a], i), tarefa(E[b], i), dim=0).item()
                for a, b in combinations(DOMINIOS, 2)) / 3
            for i in range(12)]
pd.DataFrame({'seed': SEED, 'camada': range(12), 'conflito': conflito}).to_csv(f'conflito_{FAMILIA}.csv', index=False)

media = {k: sum(E[d][k] for d in DOMINIOS) / 3 for k in base}
model = carregar().to(DEV).eval()


def f1_val(pesos):
    f1 = 0
    for d in DOMINIOS:
        model.load_state_dict(pesos(d))
        f1 += macro_f1(model, val[d]) / 3
    return f1


k0 = f1_val(lambda d: media)
k12 = f1_val(lambda d: {k: E[d][k] if any(ffn(k, i) for i in range(12)) else v for k, v in media.items()})
print(f'k0 {k0:.4f} | k12 {k12:.4f} | k12 - k0 {100 * (k12 - k0):.2f} p.p.')
