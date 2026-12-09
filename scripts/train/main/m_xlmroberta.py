from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = 'xlm-roberta-base'
FAMILIA = 'roberta'
SEEDS = [0, 2, 3]  # a seed 1 foi trocada pela 3: o especialista de filmes colapsou (Métodos, desvio 6)
FP16 = True
DEV = 'cuda'
DOMINIOS = ['b2w', 'apps', 'movies']

df = pd.read_csv('data/main/concatenated.csv', low_memory=False).dropna(subset=['review_text', 'polarity'])
D = {d: df[df['dataset'].str.contains(d, case=False)].drop_duplicates('review_text')
        .groupby('polarity').sample(13500, random_state=0).sample(frac=1, random_state=0)
        .astype({'polarity': int}).reset_index(drop=True)
     for d in DOMINIOS}


def parte(inicio, fim):
    return pd.concat([D[d].iloc[inicio:fim].assign(dominio=d, idx=lambda t: t.index) for d in DOMINIOS],
                     ignore_index=True)


treino = {d: D[d].iloc[:20000] for d in DOMINIOS}
val = parte(20000, 22000).assign(rota=lambda t: t.dominio)
teste = parte(22000, 27000).merge(pd.read_csv('rotas.csv'), on=['dominio', 'idx']).rename(columns={'dominio_previsto': 'rota'})
assert len(teste) == 15000, 'rotas.csv incompleto'

tok = AutoTokenizer.from_pretrained(BASE)


def lote(textos):
    return tok(list(textos), truncation=True, max_length=128, padding=True, return_tensors='pt').to(DEV)


def carregar(seed):
    torch.manual_seed(seed)
    # dtype explícito: no Transformers 5, o mDeBERTa viria em fp16 (como foi salvo) e o treino daria NaN.
    return AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2, dtype=torch.float32)


def treinar(dados, seed, fp16=FP16):
    model = carregar(seed).to(DEV).train()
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


def especialista(seed, d):
    arq = Path(f'especialistas/{FAMILIA}/seed{seed}/{d}.pt')
    if not arq.exists():
        pesos = treinar(treino[d], seed) or treinar(treino[d], seed, False)
        arq.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.half() for k, v in pesos.items()}, arq)
    return {k: v.float() for k, v in torch.load(arq).items()}


def ffn(k, i):
    return k.startswith((f'roberta.encoder.layer.{i}.intermediate.', f'roberta.encoder.layer.{i}.output.dense.'))


def tarefa(pesos, i):
    return torch.cat([(pesos[k] - base[k]).flatten() for k in base if ffn(k, i)])


def hibrido(camadas, d):
    return {k: E[d][k] if any(ffn(k, i) for i in camadas) else v for k, v in media.items()}


@torch.no_grad()
def prever(textos):
    return [p for i in range(0, len(textos), 32)
            for p in model(**lote(textos.iloc[i:i + 32])).logits.argmax(-1).tolist()]


def avaliar(dados, config, pesos):
    for rota, g in dados.groupby('rota'):
        model.load_state_dict(pesos(rota))
        linhas.append(pd.DataFrame({'seed': seed, 'config': config, 'dominio': g.dominio, 'idx': g.idx,
                                    'y': g.polarity, 'pred': prever(g.review_text)}))


linhas, conflitos = [], []
for seed in SEEDS:
    base = carregar(seed).state_dict()
    E = {d: especialista(seed, d) for d in DOMINIOS}
    conflito = [sum(1 - torch.cosine_similarity(tarefa(E[a], i), tarefa(E[b], i), dim=0).item()
                    for a, b in combinations(DOMINIOS, 2)) / 3
                for i in range(12)]
    conflitos.append(pd.DataFrame({'seed': seed, 'camada': range(12), 'conflito': conflito}))
    media = {k: sum(E[d][k] for d in DOMINIOS) / 3 for k in base}
    ordem = np.argsort(conflito)
    model = carregar(seed).to(DEV).eval()

    for c in range(12):
        avaliar(val, f'camada{c}', lambda d: hibrido([c], d))
    configs = {'k0': [], 'k12': range(12), 'k4_maior': ordem[-4:], 'k4_menor': ordem[:4],
               **{f'k4_sorteio{s}': np.random.default_rng(s).choice(12, 4, replace=False) for s in range(5)}}
    for nome, camadas in configs.items():
        avaliar(teste, nome, lambda d: hibrido(camadas, d))
    avaliar(teste, 'especialista', lambda d: E[d])
    del model

pd.concat(conflitos).to_csv(f'conflito_{FAMILIA}.csv', index=False)
preds = pd.concat(linhas)
assert len(preds) == len(SEEDS) * (12 * 6000 + 10 * 15000)
preds.to_csv(f'preds_{FAMILIA}.csv', index=False)
print(f'preds_{FAMILIA}.csv: {len(preds)} linhas')
