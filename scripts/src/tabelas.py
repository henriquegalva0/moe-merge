"""Tabelas 1 e 2 a partir das saídas das 3 famílias (Etapa C).

    python scripts/src/tabelas.py          -> mostra as tabelas e grava tabelas.md
    python scripts/src/tabelas.py PASTA    (procura os CSVs em PASTA; padrão: pasta atual)

Lê preds_<familia>.csv, conflito_<familia>.csv e rotas.csv. Família sem arquivos é pulada.

- Tabela 1: Macro-F1 no teste (média entre domínios), média ± desvio-padrão entre seeds.
  "k4_sorteio" é a média dos 5 sorteios dentro de cada seed. "especialista" (o modelo
  inteiro escolhido pelo roteador) entra como referência.
- Tabela 2: H1, H2 e H3 com IC de 95% e decisão por família, calculados por
  bootstrap.py, mais o acerto do roteador.
- Linha Decisão: a hipótese generaliza só se for confirmada nas 3 famílias. H1 é
  sempre exploratória (só 12 camadas).
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent))
import bootstrap  # noqa: E402

FAMILIAS = {'bert': 'BERT', 'roberta': 'RoBERTa', 'deberta': 'DeBERTa'}
SORTEIOS = [f'k4_sorteio{s}' for s in range(5)]
COLUNAS_T1 = ['k0', 'k4_maior', 'k4_menor', 'k4_sorteio', 'k12', 'especialista']


def f1_teste_por_seed(preds):
    """Macro-F1 no teste: uma linha por seed, uma coluna por config."""
    teste = preds[~preds.config.str.startswith('camada')]
    f1 = (teste.groupby(['seed', 'config', 'dominio'])[['y', 'pred']]
          .apply(lambda g: f1_score(g.y, g.pred, average='macro'))
          .groupby(['seed', 'config']).mean()
          .unstack('config'))
    f1['k4_sorteio'] = f1[SORTEIOS].mean(axis=1)
    return f1


def media_dp(serie):
    return f'{serie.mean():.4f} ± {serie.std():.4f}' if len(serie) > 1 else f'{serie.mean():.4f}'


def formatar_h(r, escala, unidade):
    if r['estimativa'] != r['estimativa']:  # NaN: na H3, quando k12 não supera k0
        return f"indefinida, k12 não supera k0 ({r['decisao']})"
    baixo, cima = (escala * v for v in r['ic'])
    return f"{escala * r['estimativa']:.2f}{unidade} [{baixo:.2f}; {cima:.2f}] ({r['decisao']})"


def main():
    pasta = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
    rotas = pd.read_csv(pasta / 'rotas.csv')
    t1, t2, decisoes = [], [], {h: {} for h in ('H1', 'H2', 'H3')}

    for familia, nome in FAMILIAS.items():
        arq_preds, arq_conf = pasta / f'preds_{familia}.csv', pasta / f'conflito_{familia}.csv'
        if not (arq_preds.exists() and arq_conf.exists()):
            print(f'{nome}: faltam {arq_preds.name} ou {arq_conf.name}; família pulada.')
            continue
        preds, conflito = pd.read_csv(arq_preds), pd.read_csv(arq_conf)
        print(f'{nome}: calculando (seeds {sorted(int(s) for s in preds.seed.unique())})...')

        f1 = f1_teste_por_seed(preds)
        t1.append(f'| {nome} | ' + ' | '.join(media_dp(f1[c]) for c in COLUNAS_T1) + ' |')

        linha = bootstrap.linha_tabela2(preds, conflito, rotas)
        for h in decisoes:
            decisoes[h][familia] = linha[h]['decisao']
        t2.append(f"| {nome} | {formatar_h(linha['H1'], 1, '')} | {formatar_h(linha['H2'], 1, ' p.p.')} | "
                  f"{formatar_h(linha['H3'], 100, '%')} | {100 * linha['roteador']:.1f}% |")

    def decisao_final(h):
        d = decisoes[h]
        if len(d) < len(FAMILIAS):
            texto = f'incompleta ({len(d)} de {len(FAMILIAS)} famílias)'
        else:
            confirmadas = sum(v == 'confirmada' for v in d.values())
            texto = ('generaliza' if confirmadas == len(FAMILIAS)
                     else f'não generaliza (confirmada em {confirmadas} de {len(FAMILIAS)})')
        return texto + (', exploratória' if h == 'H1' else '')

    saida = '\n'.join([
        '**Tabela 1.** Macro-F1 no teste (média ± desvio-padrão entre seeds).',
        '',
        '| Família | k = 0 | k = 4 maior | k = 4 menor | k = 4 sorteio | k = 12 | especialista |',
        '|---|---|---|---|---|---|---|',
        *t1,
        '',
        '**Tabela 2.** Teste das hipóteses: estimativa, [IC de 95%] e decisão.',
        '',
        '| Família | H1: Spearman | H2: diferença (p.p.) | H3: recuperação (%) | Roteador: acerto (%) |',
        '|---|---|---|---|---|',
        *t2,
        f"| **Decisão** | {decisao_final('H1')} | {decisao_final('H2')} | {decisao_final('H3')} | — |",
        '',
    ])
    (pasta / 'tabelas.md').write_text(saida, encoding='utf-8')
    print('\n' + saida)
    print(f'Gravado em {pasta / "tabelas.md"}')


if __name__ == '__main__':
    main()
