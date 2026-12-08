"""Testa scripts/src/bootstrap.py com CSVs falsos de resposta conhecida."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).parents[1] / 'scripts' / 'src' / 'bootstrap.py'
sys.path.insert(0, str(SCRIPT.parent))
import bootstrap  # noqa: E402

DOMINIOS = ['b2w', 'apps', 'movies']
N = 200  # textos por domínio


def preds_falsas(erros, seeds=(0, 1, 2), inicio=0):
    """`erros[config]` = quantos textos a config erra em cada domínio (os primeiros).

    Os rótulos alternam 0 e 1. Com um número par de erros, as duas classes erram
    igual e o Macro-F1 é exatamente 1 − erros/N.
    """
    y = np.arange(N) % 2
    return pd.concat([
        pd.DataFrame({'seed': s, 'config': c, 'dominio': d, 'idx': range(inicio, inicio + N),
                      'y': y, 'pred': np.where(np.arange(N) < e, 1 - y, y)})
        for s in seeds for c, e in erros.items() for d in DOMINIOS
    ], ignore_index=True)


def arquivos_falsos():
    # Validação: quanto maior a camada, mais conflito e menos erros (mesma ordem: H1 = 1).
    val = preds_falsas({f'camada{c}': 2 * (12 - c) for c in range(12)})
    conflito = pd.DataFrame([{'seed': s, 'camada': c, 'conflito': 0.5 + c / 100} for s in range(3) for c in range(12)])
    # Teste: F1 de 0,8 (k0), 0,9 (k4_maior), 1,0 (k12) e 0,4 (sorteios): H2 = 50 p.p. e H3 = 0,5.
    teste = preds_falsas({'k0': 40, 'k4_maior': 20, 'k12': 0, **{f'k4_sorteio{s}': 120 for s in range(5)}}, inicio=N)
    rotas = pd.DataFrame({'dominio': ['b2w'] * 9 + ['apps'], 'idx': range(10),
                          'dominio_previsto': ['b2w'] * 9 + ['movies']})
    return pd.concat([val, teste]), conflito, rotas


def test_linha_da_tabela2_com_respostas_conhecidas():
    linha = bootstrap.linha_tabela2(*arquivos_falsos())
    assert linha['H1']['estimativa'] == pytest.approx(1.0)
    assert linha['H2']['estimativa'] == pytest.approx(50.0)
    assert linha['H3']['estimativa'] == pytest.approx(0.5)
    assert linha['roteador'] == pytest.approx(0.9)
    for h in ('H1', 'H2', 'H3'):
        baixo, cima = linha[h]['ic']
        assert baixo <= linha[h]['estimativa'] <= cima
    # H2 bem acima de 1 p.p. e H3 bem abaixo de 90%; H1 tem 12 camadas com F1 bem separados.
    assert [linha[h]['decisao'] for h in ('H1', 'H2', 'H3')] == ['confirmada', 'confirmada', 'refutada']


def test_bootstrap_e_pareado():
    """Configs idênticas: se os textos sorteados são os mesmos para todas, a diferença é sempre 0."""
    rng = np.random.default_rng(1)
    preds = preds_falsas({'k4_maior': 0, **{f'k4_sorteio{s}': 0 for s in range(5)}})
    aleatorio = rng.integers(2, size=(3, N * 3))  # uma predição aleatória por seed e texto, igual em todas as configs
    for s in range(3):
        for c in preds.config.unique():
            preds.loc[(preds.seed == s) & (preds.config == c), 'pred'] = aleatorio[s]
    est, baixo, cima = bootstrap.bootstrap(preds, ['k4_maior'] + [f'k4_sorteio{s}' for s in range(5)],
                                           lambda f1: 100 * (f1[:, 0] - f1[:, 1:].mean(1)))
    assert (est, baixo, cima) == pytest.approx((0, 0, 0), abs=1e-9)


def test_falta_de_config_da_erro():
    preds = preds_falsas({'k0': 0, 'k12': 0})
    with pytest.raises(ValueError, match='Faltam'):
        bootstrap.alinhar(preds, ['k0', 'k4_maior', 'k12'])


def test_linha_de_comando(tmp_path):
    caminhos = []
    for nome, df in zip(['preds', 'conflito', 'rotas'], arquivos_falsos()):
        caminhos.append(tmp_path / f'{nome}.csv')
        df.to_csv(caminhos[-1], index=False)
    saida = subprocess.run([sys.executable, str(SCRIPT), *map(str, caminhos)],
                           capture_output=True, text=True, check=True).stdout
    assert 'H2: 50.00 p.p.' in saida and 'H3: 50.00%' in saida and 'Roteador: 90.0%' in saida
