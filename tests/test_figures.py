import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).parents[1] / 'scripts' / 'src' / 'figures.py'


def test_figuras(tmp_path):
    rng = np.random.default_rng(0)
    for f in ['bert', 'roberta', 'deberta']:
        c = pd.MultiIndex.from_product([range(3), range(12)], names=['seed', 'camada']).to_frame(index=False)
        c.assign(conflito=rng.random(len(c))).to_csv(tmp_path / f'conflito_{f}.csv', index=False)
        p = pd.MultiIndex.from_product([range(3), ['k0', 'k4_maior', 'k4_menor', 'k12'], ['b2w', 'apps', 'movies'], range(50)],
                                       names=['seed', 'config', 'dominio', 'idx']).to_frame(index=False)
        p['y'] = p.idx % 2
        p['pred'] = np.where(rng.random(len(p)) < 0.9, p.y, 1 - p.y)
        p.to_csv(tmp_path / f'preds_{f}.csv', index=False)
    subprocess.run([sys.executable, str(SCRIPT), str(tmp_path)], check=True)
    assert (tmp_path / 'figura1.png').exists() and (tmp_path / 'figura2.png').exists()
