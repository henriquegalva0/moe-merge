"""Conferência do concatenated.csv (Etapa A, item 2 e 3 do Sandro).

Roda: .venv/bin/python conferir_dados.py
Saída: conferencia_dados.txt (mesma pasta).
"""
import pandas as pd

ARQ = 'dados/concatenated.csv'
DOM = 'dataset'
LINHAS = []

def log(*a):
    s = ' '.join(str(x) for x in a)
    LINHAS.append(s)
    print(s)

df = pd.read_csv(ARQ, low_memory=False)
log('Arquivo:', ARQ)
log('Linhas totais:', len(df))
log('Colunas:', list(df.columns))
log()

log('Valores da coluna de domínio (%r):' % DOM)
log(df[DOM].value_counts(dropna=False).to_string())
log()

log('Valores de polarity (bruto):')
log(df['polarity'].value_counts(dropna=False).sort_index().to_string())
log()

limpo = df.dropna(subset=['review_text', 'polarity'])
log('Após dropna(review_text, polarity):', len(limpo))
log('Textos vazios (só espaço):', int((limpo['review_text'].str.strip() == '').sum()))
log()

log('Sem duplicatas de review_text, POR DOMÍNIO (o que a divisão do grupo usa):')
ok = True
for d in ['b2w', 'apps', 'movies']:
    sub = limpo[limpo[DOM].str.contains(d, case=False)].drop_duplicates('review_text')
    alvo = sub[DOM].unique().tolist()
    vc = sub['polarity'].astype(int).value_counts().sort_index()
    minimo = int(vc.min())
    log(f'- {d}: dataset={alvo} | n={len(sub)} | por classe: {vc.to_dict()} | '
        f'classe 1 negativo={int(vc.get(0, 0) >= 13500)} | mínimo={minimo} '
        f'| {"OK" if minimo >= 13500 else "INSUFICIENTE"}')
    ok &= minimo >= 13500
log('Mínimo de 13.500 por classe em todos os domínios:', 'SIM' if ok else 'NÃO')
log()

log('Sem duplicatas no arquivo INTEIRO (informativo):')
todo = limpo.drop_duplicates('review_text')
log(todo.groupby(DOM)['polarity'].agg(['size', lambda s: (s.astype(int) == 0).sum(),
                                        lambda s: (s.astype(int) == 1).sum()])
    .rename(columns={'<lambda_0>': 'negativos', '<lambda_1>': 'positivos'}).to_string())

with open('conferencia_dados.txt', 'w') as f:
    f.write('\n'.join(LINHAS) + '\n')
