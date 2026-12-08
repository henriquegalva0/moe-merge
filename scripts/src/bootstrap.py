"""Script de IC: de um preds_<familia>.csv para uma linha da Tabela 2.

    python scripts/src/bootstrap.py preds_roberta.csv conflito_roberta.csv rotas.csv

- H1 (validação): Spearman entre o conflito médio da camada e o Macro-F1 de camadaX.
- H2 (teste): k4_maior menos a média de k4_sorteio0 … k4_sorteio4, em p.p.
- H3 (teste): recuperação = (k4_maior − k0) / (k12 − k0).
- IC de 95%: 1.000 reamostras dos textos (pares dominio, idx). Na mesma reamostra
  os textos são os mesmos em todas as seeds e configs: o bootstrap é pareado.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REAMOSTRAS = 1000
LIMIARES = {'H1': 0.5, 'H2': 1.0, 'H3': 0.9}
TEXTO = ['dominio', 'idx']


def alinhar(preds, configs):
    """Uma linha por texto: y (n,), pred (n, seeds, configs) e dominio (n,)."""
    df = preds[preds.config.isin(configs)]
    seeds = sorted(df.seed.unique())
    tabela = df.pivot(index=TEXTO, columns=['seed', 'config'], values='pred')  # erro se houver repetição
    colunas = pd.MultiIndex.from_product([seeds, configs])
    if not colunas.isin(tabela.columns).all() or tabela.isna().any().any():
        raise ValueError(f'Faltam predições de alguma seed ou config entre {configs}.')
    y = df.drop_duplicates(TEXTO).set_index(TEXTO).y.loc[tabela.index].to_numpy()
    pred = tabela[colunas].to_numpy().reshape(len(tabela), len(seeds), len(configs))
    return y, pred, tabela.index.get_level_values('dominio').to_numpy()


def macro_f1(y, pred, dominio, pesos):
    """Macro-F1 por domínio e depois a média entre domínios: (reamostras, seeds, configs).

    pesos[b, i] = quantas vezes o texto i saiu na reamostra b. Assim, contar acertos
    numa reamostra vira uma multiplicação de matrizes, sem montar a reamostra.
    """
    forma = (len(pesos), *pred.shape[1:])
    pred, y = pred.reshape(len(y), -1), y[:, None]
    por_dominio = []
    for d in np.unique(dominio):
        m = dominio == d
        f1 = 0
        for c in (0, 1):
            vp = (pesos[:, m] @ ((y[m] == c) & (pred[m] == c)).astype(np.float32)).astype(float)
            erros = (pesos[:, m] @ ((y[m] == c) != (pred[m] == c)).astype(np.float32)).astype(float)
            f1 = f1 + 2 * vp / np.maximum(2 * vp + erros, 1)  # erros = falsos positivos + falsos negativos
        por_dominio.append(f1 / 2)
    return np.mean(por_dominio, axis=0).reshape(forma)


def bootstrap(preds, configs, estatistica):
    """Estimativa nos dados reais e IC de 95%. A média entre seeds vem antes da estatística."""
    y, pred, dominio = alinhar(preds, configs)
    n = len(y)
    sorteio = np.random.default_rng(0).integers(n, size=(REAMOSTRAS, n))
    pesos = np.stack([np.bincount(s, minlength=n) for s in sorteio]).astype(np.float32)
    with np.errstate(invalid='ignore', divide='ignore'):
        estimativa = estatistica(macro_f1(y, pred, dominio, np.ones((1, n), np.float32)).mean(1))[0]
        valores = estatistica(macro_f1(y, pred, dominio, pesos).mean(1))
    # Uma reamostra sem valor (NaN) conta contra: alarga o IC em vez de sumir dele.
    corte = int(REAMOSTRAS * 0.025)
    baixo = np.sort(np.where(np.isnan(valores), -np.inf, valores))[corte]
    cima = np.sort(np.where(np.isnan(valores), np.inf, valores))[-1 - corte]
    return float(estimativa), float(baixo), float(cima)


def decidir(estimativa, baixo, cima, limiar):
    if np.isnan(estimativa) or baixo < limiar <= cima:
        return 'inconclusiva'
    return 'confirmada' if baixo >= limiar else 'refutada'


def linha_tabela2(preds, conflito, rotas):
    conflito = conflito.groupby('camada').conflito.mean()  # conflito médio entre seeds

    def spearman(f1):
        a = rankdata(f1, axis=-1) - (len(conflito) + 1) / 2
        b = rankdata(conflito.to_numpy()) - (len(conflito) + 1) / 2
        return (a @ b) / np.sqrt((a ** 2).sum(-1) * (b ** 2).sum())

    def recuperacao(f1):
        k0, k4, k12 = f1.T
        return np.where(k12 > k0, (k4 - k0) / (k12 - k0), np.nan)

    # H1 usa camadaX direto: subtrair o k0 não muda a ordem das camadas, e Spearman só vê a ordem.
    hipoteses = {
        'H1': (spearman, [f'camada{c}' for c in conflito.index]),
        'H2': (lambda f1: 100 * (f1[:, 0] - f1[:, 1:].mean(1)), ['k4_maior'] + [f'k4_sorteio{s}' for s in range(5)]),
        'H3': (recuperacao, ['k0', 'k4_maior', 'k12']),
    }
    linha = {}
    for h, (estatistica, configs) in hipoteses.items():
        est, baixo, cima = bootstrap(preds, configs, estatistica)
        linha[h] = dict(estimativa=est, ic=(baixo, cima), decisao=decidir(est, baixo, cima, LIMIARES[h]))
    linha['roteador'] = float((rotas.dominio_previsto == rotas.dominio).mean())
    return linha


if __name__ == '__main__':
    preds, conflito, rotas = (pd.read_csv(f) for f in sys.argv[1:4])
    linha = linha_tabela2(preds, conflito, rotas)
    for h, escala, unidade in [('H1', 1, ''), ('H2', 1, ' p.p.'), ('H3', 100, '%')]:
        r = linha[h]
        baixo, cima = (escala * v for v in r['ic'])
        print(f"{h}: {escala * r['estimativa']:.2f}{unidade}  IC 95% [{baixo:.2f}; {cima:.2f}]  -> {r['decisao']}")
    print(f"Roteador: {100 * linha['roteador']:.1f}% de acerto")
