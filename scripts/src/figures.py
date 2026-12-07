import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

FAMILIAS = ['bert', 'roberta', 'deberta']
CONFIGS = ['k0', 'k4_maior', 'k12']
pasta = Path(sys.argv[1])


def macro_f1(familia):
    p = pd.read_csv(pasta / f'preds_{familia}.csv')
    return (p[p.config.isin(CONFIGS)]
            .groupby(['seed', 'config', 'dominio']).apply(lambda g: f1_score(g.y, g.pred, average='macro'))
            .groupby(['seed', 'config']).mean()
            .groupby('config').agg(['mean', 'std']))


conflito = pd.DataFrame({f: pd.read_csv(pasta / f'conflito_{f}.csv').groupby('camada').conflito.mean() for f in FAMILIAS})
ax = conflito.plot(marker='o', xticks=range(12), xlabel='Camada', ylabel='Conflito (1 − cosseno)')
ax.figure.savefig(pasta / 'figura1.png', dpi=200, bbox_inches='tight')

f1 = pd.concat({f: macro_f1(f) for f in FAMILIAS})
media, dp = (f1[c].unstack().loc[FAMILIAS, CONFIGS] for c in ['mean', 'std'])
ax = media.plot.bar(yerr=dp, rot=0, xlabel='Família', ylabel='Macro-F1', ylim=(media.min().min() - 0.05, 1))
ax.figure.savefig(pasta / 'figura2.png', dpi=200, bbox_inches='tight')
