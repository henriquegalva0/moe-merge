from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = 'xlm-roberta-base'
FAMILIA = 'roberta'
SEEDS = [0, 1, 2]  # a seed 0 reaproveita os especialistas e o conflito do piloto
FP16 = True
DEV = 'cuda'
DOMINIOS = ['b2w', 'apps', 'movies']
PREDS, CONFLITO, ROTAS = Path(f'preds_{FAMILIA}.csv'), Path(f'conflito_{FAMILIA}.csv'), Path('rotas.csv')

df = pd.read_csv('data/main/concatenated.csv', low_memory=False).dropna(subset=['review_text', 'polarity'])
D = {d: df[df['dataset'].str.contains(d, case=False)].drop_duplicates('review_text')
        .groupby('polarity').sample(13500, random_state=0).sample(frac=1, random_state=0)
        .astype({'polarity': int}).reset_index(drop=True)
     for d in DOMINIOS}
treino = {d: D[d].iloc[:20000] for d in DOMINIOS}


def textos(ini, fim):
    """Uma linha por texto: dominio, idx (posição em D[d]), y e review_text."""
    return (pd.concat(D[d].iloc[ini:fim].assign(dominio=d) for d in DOMINIOS)
            .rename_axis('idx').reset_index().rename(columns={'polarity': 'y'}))


val = textos(20000, 22000).assign(rota=lambda t: t.dominio)  # validação: domínio verdadeiro
teste = textos(22000, None)
if ROTAS.exists():  # teste: domínio previsto pelo roteador
    teste = teste.merge(pd.read_csv(ROTAS).rename(columns={'dominio_previsto': 'rota'}), on=['dominio', 'idx'], how='left')
    assert teste.rota.notna().all(), 'rotas.csv não cobre todos os textos de teste'
else:
    print(f'{ROTAS} não encontrado: só treino e validação. Rode de novo quando ele existir para fazer o teste.')

tok = AutoTokenizer.from_pretrained(BASE)
SORTEIOS = {f'k4_sorteio{s}': np.random.default_rng(s).choice(12, 4, replace=False) for s in range(5)}


def lote(textos):
    return tok(list(textos), truncation=True, max_length=128, padding=True, return_tensors='pt').to(DEV)


def carregar(seed):
    torch.manual_seed(seed)
    return AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2)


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
            if loss.isnan():  # fp16 instável: o chamador treina de novo em fp32
                assert fp16, 'loss NaN sem fp16'
                return None
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
    pesos = {k: v.cpu() for k, v in model.state_dict().items()}
    del model, opt  # libera a GPU para o próximo especialista
    torch.cuda.empty_cache()
    return pesos


@torch.no_grad()
def prever(model, textos):
    return [p for i in range(0, len(textos), 32)
            for p in model(**lote(textos.iloc[i:i + 32])).logits.argmax(-1).tolist()]


def ffn(k, i):
    return k.startswith((f'roberta.encoder.layer.{i}.intermediate.', f'roberta.encoder.layer.{i}.output.dense.'))


def tarefa(pesos, i):
    return torch.cat([(pesos[k] - base[k]).flatten() for k in base if ffn(k, i)])


def anexar(tabela, arquivo):
    tabela.to_csv(arquivo, mode='a', header=not arquivo.exists(), index=False)


base = carregar(0).state_dict()  # as FFNs do modelo base não dependem da seed
for seed in SEEDS:
    pasta = Path(f'especialistas/{FAMILIA}/seed{seed}')
    pasta.mkdir(parents=True, exist_ok=True)
    E = {}
    for d in DOMINIOS:  # especialista já salvo é carregado, não treinado de novo
        arq = pasta / f'{d}.pt'
        if arq.exists():
            E[d] = {k: v.float() for k, v in torch.load(arq).items()}
        else:
            E[d] = treinar(treino[d], seed) or treinar(treino[d], seed, False)
            torch.save({k: v.half() for k, v in E[d].items()}, arq)

    if not CONFLITO.exists() or seed not in pd.read_csv(CONFLITO).seed.values:
        conflito = [sum(1 - torch.cosine_similarity(tarefa(E[a], i), tarefa(E[b], i), dim=0).item()
                        for a, b in combinations(DOMINIOS, 2)) / 3
                    for i in range(12)]
        anexar(pd.DataFrame({'seed': seed, 'camada': range(12), 'conflito': conflito}), CONFLITO)
    ordem = pd.read_csv(CONFLITO).query('seed == @seed').sort_values('conflito').camada.to_numpy()

    media = {k: sum(E[d][k] for d in DOMINIOS) / 3 for k in E[DOMINIOS[0]]}
    configs = [(val, {f'camada{c}': [c] for c in range(12)})]
    if ROTAS.exists():
        configs.append((teste, {'k0': [], 'k12': range(12), 'k4_maior': ordem[-4:], 'k4_menor': ordem[:4],
                                **SORTEIOS, 'especialista': None}))  # None = especialista inteiro
    feitas = set(pd.read_csv(PREDS).query('seed == @seed').config) if PREDS.exists() else set()
    model = carregar(seed).to(DEV).eval()
    for dados, camadas in configs:
        for config, sep in camadas.items():
            if config in feitas:
                continue
            pred = {}
            for rota, g in dados.groupby('rota'):  # cada texto usa as FFNs do especialista da sua rota
                model.load_state_dict(E[rota] if sep is None else
                                      {k: E[rota][k] if any(ffn(k, i) for i in sep) else v for k, v in media.items()})
                pred.update(zip(g.index, prever(model, g.review_text)))
            anexar(dados.assign(seed=seed, config=config, pred=pd.Series(pred))
                   [['seed', 'config', 'dominio', 'idx', 'y', 'pred']], PREDS)  # config inteira de uma vez: retomável
            print(f'seed {seed} | {config} pronta')
    del model, E, media
    torch.cuda.empty_cache()
