"""Roteador: TF-IDF + regressão logística que prevê o domínio de cada texto.

    python scripts/src/router.py          -> rotas.csv (dominio, idx, dominio_previsto)

- Treino: os 60 mil textos de treino (20 mil por domínio); o rótulo é o domínio.
- C: escolhido pelo acerto na validação (6 mil textos), entre VALORES_C.
- Teste: prevê o domínio dos 15 mil textos de teste. O teste só é usado aqui,
  depois de o C estar escolhido.
- A divisão é fixa e o roteador não usa nenhum modelo neural, por isso o mesmo
  rotas.csv serve às 3 seeds e às 3 famílias.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

DOMINIOS = ['b2w', 'apps', 'movies']
VALORES_C = [0.3, 1, 3, 10, 30]

# Divisão combinada (docs/steps/etapa-1.md). usecols só economiza memória: as linhas são as mesmas.
df = pd.read_csv('data/main/concatenated.csv', low_memory=False,
                 usecols=['dataset', 'review_text', 'polarity']).dropna(subset=['review_text', 'polarity'])
D = {d: df[df['dataset'].str.contains(d, case=False)].drop_duplicates('review_text')
        .groupby('polarity').sample(13500, random_state=0).sample(frac=1, random_state=0)
        .astype({'polarity': int}).reset_index(drop=True)
     for d in DOMINIOS}
del df


def parte(inicio, fim):
    return pd.concat([D[d].iloc[inicio:fim].assign(dominio=d, idx=lambda t: t.index) for d in DOMINIOS],
                     ignore_index=True)


treino, val, teste = parte(0, 20000), parte(20000, 22000), parte(22000, 27000)

# Palavras e pares de palavras que aparecem em pelo menos 2 textos de treino;
# sublinear_tf usa 1 + log(contagem), para uma palavra repetida não dominar o texto.
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X_treino = tfidf.fit_transform(treino.review_text.astype(str))
X_val = tfidf.transform(val.review_text.astype(str))
X_teste = tfidf.transform(teste.review_text.astype(str))
print(f'TF-IDF: {X_treino.shape[1]} termos')

acerto_val = {}
for C in VALORES_C:
    clf = LogisticRegression(C=C, max_iter=3000).fit(X_treino, treino.dominio)
    acerto_val[C] = (clf.predict(X_val) == val.dominio).mean()
    print(f'C = {C:>4}: acerto na validação {100 * acerto_val[C]:.2f}%')
C = max(VALORES_C, key=lambda c: (acerto_val[c], -c))  # empate: o C menor (modelo mais simples)

roteador = LogisticRegression(C=C, max_iter=3000).fit(X_treino, treino.dominio)
teste['dominio_previsto'] = roteador.predict(X_teste)
teste[['dominio', 'idx', 'dominio_previsto']].to_csv('rotas.csv', index=False)

# Acerto no teste, com IC de 95% por bootstrap sobre os textos.
acertou = (teste.dominio_previsto == teste.dominio).to_numpy()
sorteio = np.random.default_rng(0).integers(len(acertou), size=(1000, len(acertou)))
baixo, cima = np.percentile(acertou[sorteio].mean(1), [2.5, 97.5])
print(f'\nC escolhido: {C}')
print(f'Acerto no teste: {100 * acertou.mean():.2f}%  IC 95% [{100 * baixo:.2f}; {100 * cima:.2f}]')
for d in DOMINIOS:
    print(f'  {d:7s} {100 * acertou[teste.dominio == d].mean():.2f}%')
print('Matriz de confusão (linhas = verdadeiro, colunas = previsto, na ordem', DOMINIOS, '):')
print(confusion_matrix(teste.dominio, teste.dominio_previsto, labels=DOMINIOS))
print('rotas.csv: 15000 linhas' if len(teste) == 15000 else f'ATENÇÃO: rotas.csv com {len(teste)} linhas')
