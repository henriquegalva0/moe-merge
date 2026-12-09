"""Tabelas 1 e 2 a partir das saídas das 3 famílias (Etapa C).

    python scripts/src/tabelas.py          -> mostra as tabelas, grava tabelas.md e preenche Tabelas_1_e_2.xlsx
    python scripts/src/tabelas.py PASTA    (procura os CSVs e a planilha em PASTA; padrão: pasta atual)

Lê preds_<familia>.csv, conflito_<familia>.csv e rotas.csv. Família sem arquivos é pulada.

- Tabela 1: Macro-F1 no teste (média entre domínios), média ± desvio-padrão entre seeds.
  "k4_sorteio" é a média dos 5 sorteios dentro de cada seed. "especialista" (o modelo
  inteiro escolhido pelo roteador) entra só no tabelas.md, como referência.
- Tabela 2: H1, H2 e H3 com IC de 95% e decisão por família, calculados por
  bootstrap.py, mais o acerto do roteador.
- Linha Decisão: a hipótese generaliza só se for confirmada nas 3 famílias. H1 é
  sempre exploratória (só 12 camadas).

Os números saem no formato da planilha do grupo (vírgula decimal; "0,912 ± 0,004";
"valor [inferior; superior]"), iguais no tabelas.md e na planilha. Se a planilha não
existir na pasta, ela é criada em branco pelo criar_planilha.py antes de ser preenchida.
"""
import re
import subprocess
import sys
from pathlib import Path

import openpyxl
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent))
import bootstrap  # noqa: E402

FAMILIAS = {'bert': 'BERT', 'roberta': 'RoBERTa', 'deberta': 'DeBERTa'}
SORTEIOS = [f'k4_sorteio{s}' for s in range(5)]
COLUNAS_T1 = ['k0', 'k4_maior', 'k4_menor', 'k4_sorteio', 'k12']  # as colunas da planilha
PLANILHA = 'Tabelas_1_e_2.xlsx'


def f1_teste_por_seed(preds):
    """Macro-F1 no teste: uma linha por seed, uma coluna por config."""
    teste = preds[~preds.config.str.startswith('camada')]
    f1 = (teste.groupby(['seed', 'config', 'dominio'])[['y', 'pred']]
          .apply(lambda g: f1_score(g.y, g.pred, average='macro'))
          .groupby(['seed', 'config']).mean()
          .unstack('config'))
    f1['k4_sorteio'] = f1[SORTEIOS].mean(axis=1)
    return f1


def num(x, casas):
    return f'{x:.{casas}f}'.replace('.', ',')


def media_dp(serie):
    return f'{num(serie.mean(), 3)} ± {num(serie.std(), 3)}' if len(serie) > 1 else num(serie.mean(), 3)


def formatar_h(r, escala, casas):
    if r['estimativa'] != r['estimativa']:  # NaN: na H3, quando k12 não supera k0
        return 'indefinida (k12 não supera k0)'
    baixo, cima = (escala * v for v in r['ic'])
    return f"{num(escala * r['estimativa'], casas)} [{num(baixo, casas)}; {num(cima, casas)}]"


def lista_seeds(seeds):
    *antes, ultima = [str(s) for s in seeds]
    return f"{', '.join(antes)} e {ultima}" if antes else ultima


def texto_seeds(seeds):
    """'as seeds 0, 1 e 2', com as famílias que usaram outras entre parênteses."""
    if not seeds:
        return 'as seeds'
    valores = list(seeds.values())
    comum = max(valores, key=valores.count)
    outras = [f'no {n}, {lista_seeds(s)}' for n, s in seeds.items() if s != comum]
    return f'as seeds {lista_seeds(comum)}' + (f" ({'; '.join(outras)})" if outras else '')


def preencher_planilha(arquivo, t1, t2, decisao, seeds):
    """Escreve as células das Tabelas 1 e 2, achando as linhas pelo nome na coluna A."""
    if not arquivo.exists():
        subprocess.run([sys.executable, str(Path(__file__).parent / 'criar_planilha.py')],
                       cwd=arquivo.parent, check=True, capture_output=True)
    wb = openpyxl.load_workbook(arquivo)
    for aba, valores in (('Tabela 1', t1), ('Tabela 2', t2)):
        ws = wb[aba]
        for linha in range(5, ws.max_row + 1):
            nome = ws.cell(linha, 1).value
            for coluna, v in enumerate(valores.get(nome, []), 2):
                ws.cell(linha, coluna, v)
            if aba == 'Tabela 2' and nome == 'Decisão':
                for coluna, h in enumerate(('H1', 'H2', 'H3'), 2):
                    ws.cell(linha, coluna, decisao[h])
    nota = wb['Tabela 1']['A2']
    if isinstance(nota.value, str):  # "as seeds 0, 1 e 2", com ou sem "(no RoBERTa, ...)"
        nota.value = re.sub(r'as seeds [\d, e]*\d( \([^)]*\))?', texto_seeds(seeds), nota.value, count=1)
    wb.save(arquivo)


def main():
    pasta = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
    rotas = pd.read_csv(pasta / 'rotas.csv')
    t1, t2, seeds, decisoes = {}, {}, {}, {h: {} for h in ('H1', 'H2', 'H3')}

    for familia, nome in FAMILIAS.items():
        arq_preds, arq_conf = pasta / f'preds_{familia}.csv', pasta / f'conflito_{familia}.csv'
        if not (arq_preds.exists() and arq_conf.exists()):
            print(f'{nome}: faltam {arq_preds.name} ou {arq_conf.name}; família pulada.')
            continue
        preds, conflito = pd.read_csv(arq_preds), pd.read_csv(arq_conf)
        seeds[nome] = tuple(sorted(int(s) for s in preds.seed.unique()))
        print(f'{nome}: calculando (seeds {lista_seeds(seeds[nome])})...')

        f1 = f1_teste_por_seed(preds)
        t1[nome] = [media_dp(f1[c]) for c in COLUNAS_T1 + ['especialista']]

        linha = bootstrap.linha_tabela2(preds, conflito, rotas)
        for h in decisoes:
            decisoes[h][familia] = linha[h]['decisao']
        t2[nome] = [formatar_h(linha['H1'], 1, 2), formatar_h(linha['H2'], 1, 2), formatar_h(linha['H3'], 100, 1),
                    num(100 * linha['roteador'], 1), linha['H1']['decisao'], linha['H2']['decisao'],
                    linha['H3']['decisao']]

    def decisao_final(h):
        d = decisoes[h]
        if len(d) < len(FAMILIAS):
            texto = f'incompleta ({len(d)} de {len(FAMILIAS)} famílias)'
        else:
            confirmadas = sum(v == 'confirmada' for v in d.values())
            texto = ('generaliza' if confirmadas == len(FAMILIAS)
                     else f'não generaliza (confirmada em {confirmadas} de {len(FAMILIAS)})')
        return texto + (', exploratória' if h == 'H1' else '')

    decisao = {h: decisao_final(h) for h in decisoes}
    saida = '\n'.join([
        f'**Tabela 1.** Macro-F1 no teste, média ± desvio-padrão entre {texto_seeds(seeds)}.',
        '',
        '| Família | k = 0 | k = 4 maior | k = 4 menor | k = 4 sorteio | k = 12 | especialista |',
        '|---|---|---|---|---|---|---|',
        *(f"| {nome} | {' | '.join(v)} |" for nome, v in t1.items()),
        '',
        '**Tabela 2.** Teste das hipóteses: valor [IC de 95%] e decisão.',
        '',
        '| Família | H1: Spearman | H2: diferença (p.p.) | H3: recuperação (%) | Roteador: acerto (%) |',
        '|---|---|---|---|---|',
        *(f'| {nome} | {v[0]} ({v[4]}) | {v[1]} ({v[5]}) | {v[2]} ({v[6]}) | {v[3]} |' for nome, v in t2.items()),
        f"| **Decisão** | {decisao['H1']} | {decisao['H2']} | {decisao['H3']} | — |",
        '',
    ])
    (pasta / 'tabelas.md').write_text(saida, encoding='utf-8')
    print('\n' + saida)
    print(f'Gravado em {pasta / "tabelas.md"}')

    # Na planilha, a Tabela 1 não tem a coluna "especialista".
    preencher_planilha(pasta / PLANILHA, {n: v[:len(COLUNAS_T1)] for n, v in t1.items()}, t2, decisao, seeds)
    print(f'Planilha preenchida: {pasta / PLANILHA}')


if __name__ == '__main__':
    main()
