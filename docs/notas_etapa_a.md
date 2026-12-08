# Etapa A — Sandro: dados, licenças, parâmetros e estrutura

Data: 08/12/2026. Conferido nas fontes primárias nesta data.

## 1. Arquivo de dados

- **Arquivo:** `concatenated.csv` do Kaggle (`fredericods/ptbr-sentiment-analysis-datasets`).
- **Download:** ZIP de 919.706.417 bytes, sha256 `da0f0d049ca3274d7e08f67549a49e506dff1bd7c3e9d2f45800a40ae0aa4373`. Teste de integridade do ZIP: OK.
- **Dentro do ZIP:** `b2w.csv`, `buscape.csv`, `olist.csv`, `utlc_apps.csv`, `utlc_movies.csv`, `concatenated.csv`.
- **Colunas:** `dataset, original_index, review_text, review_text_processed, review_text_tokenized, polarity, rating, kfold_polarity, kfold_rating`.
- O `.gitignore` do repositório já ignora `concatenated.csv`: **não versionar**.

## 2. Coluna de domínio e valores (avisar o grupo)

- **A coluna de domínio é `dataset`**, portanto `DOM = 'dataset'`.
- **Valores:** `b2w`, `utlc_apps`, `utlc_movies` (e também `buscape` e `olist`, que não usamos).

| Domínio do estudo | Valor em `dataset` | Linhas no arquivo |
|---|---|---|
| b2w (produtos) | `b2w` | 132.373 |
| apps (aplicativos) | `utlc_apps` | 1.039.535 |
| movies (filmes) | `utlc_movies` | 1.487.449 |
| fora do estudo | `buscape` | 84.991 |
| fora do estudo | `olist` | 41.744 |

O filtro dos scripts (`str.contains(d, case=False)` com `d` em `['b2w', 'apps', 'movies']`) casa exatamente um valor por domínio; `buscape` e `olist` ficam de fora.

## 3. Contagens por domínio e classe

Regras: sem polaridade vazia (o `dropna` remove as 3 estrelas) e sem duplicatas de `review_text` dentro de cada domínio, como na divisão do grupo. Script: `conferir_dados.py`; saída em `conferencia_dados.txt`.

| Domínio | Negativos (0) | Positivos (1) | Total | Mínimo ≥ 13.500? |
|---|---|---|---|---|
| b2w | 34.429 | 79.226 | 113.655 | Sim |
| apps | 206.719 | 538.403 | 745.122 | Sim |
| movies | 129.960 | 981.748 | 1.111.708 | Sim |

- Arquivo inteiro: 2.786.092 linhas; 399.928 sem polaridade; 2.386.163 com rótulo.
- As classes são desbalanceadas na fonte (b2w 30% negativos, movies 12%), mas a amostra de 13.500 por classe equilibra cada domínio.
- 17 textos ficam vazios depois de remover espaços. Podem cair na amostra; vale avisar o grupo.
- Observação: os domínios têm tamanhos muito diferentes (b2w tem 113 mil textos, movies 1,1 milhão). A amostra de 13.500 por classe torna os três conjuntos iguais em tamanho.

## 4. Licenças e citações

### 4.1 B2W-Reviews01
- **Licença: CC BY-NC-SA 4.0** (README de `b2wdigital/b2w-reviews01`, seção "Licensing").
- Uso acadêmico coberto (é não comercial). ShareAlike: quem redistribuir deve manter a mesma licença.
- Citação (artigo do repositório, `b2wreviews01_stil2019.pdf`):
```bibtex
@inproceedings{real2019b2w,
  author    = {Real, Livy and Oshiro, Marcio and Mafra, Alexandre},
  title     = {{B2W-Reviews01}: An Open Product Reviews Corpus},
  booktitle = {Symposium in Information and Human Language Technology (STIL)},
  year      = {2019}
}
```

### 4.2 UTLCorpus (UTLC-Movies, UTLC-Apps)
- **Licença: nenhuma declarada.** O repositório `RogerFig/UTLCorpus` não tem arquivo LICENSE; sem licença, os direitos ficam com os autores.
- O README só pede a citação:
```bibtex
@inproceedings{sousa2019bunch,
  author    = {Sousa, Rog{\'e}rio Figueredo and Brum, Henrico Bertini and Nunes, Maria das Gra{\c{c}}as Volpe},
  title     = {A Bunch of Helpfulness and Sentiment Corpora in Brazilian Portuguese},
  booktitle = {Symposium in Information and Human Language Technologies (STIL)},
  year      = {2019}
}
```

### 4.3 Pacote do Kaggle
- **Licença exibida: "Unknown".**
- Citação: Souza, F. D.; Souza Filho, J. B. O. *Sentiment Analysis on Brazilian Portuguese User Reviews*. arXiv:2112.05459, 2021.
- Os dados combinados continuam sujeitos às licenças de origem (B2W e UTLCorpus).

### 4.4 BERTimbau (`neuralmind/bert-base-portuguese-cased`)
- **Licença: MIT.**
```bibtex
@inproceedings{souza2020bertimbau,
  author    = {Souza, F{\'a}bio and Nogueira, Rodrigo and Lotufo, Roberto},
  title     = {{BERT}imbau: pretrained {BERT} models for {B}razilian {P}ortuguese},
  booktitle = {9th Brazilian Conference on Intelligent Systems (BRACIS)},
  year      = {2020}
}
```

### 4.5 XLM-RoBERTa (`FacebookAI/xlm-roberta-base`)
- **Licença: MIT** (`license: mit` no model card).
```bibtex
@inproceedings{conneau2020unsupervised,
  title     = {Unsupervised Cross-lingual Representation Learning at Scale},
  author    = {Conneau, Alexis and Khandelwal, Kartikay and Goyal, Naman and Chaudhary, Vishrav and Wenzek, Guillaume and Guzm{\'a}n, Francisco and Grave, Edouard and Ott, Myle and Zettlemoyer, Luke and Stoyanov, Veselin},
  booktitle = {Proceedings of the 58th Annual Meeting of the ACL},
  year      = {2020}
}
```

### 4.6 mDeBERTa-v3 (`microsoft/mdeberta-v3-base`)
- **Licença: MIT.**
```bibtex
@misc{he2021debertav3,
  title         = {{DeBERTaV3}: Improving {DeBERTa} using {ELECTRA}-Style Pre-Training with Gradient-Disentangled Embedding Sharing},
  author        = {He, Pengcheng and Gao, Jianfeng and Chen, Weizhu},
  year          = {2021},
  eprint        = {2111.09543},
  archivePrefix = {arXiv}
}
```

### 4.7 Consequência para o grupo
Subir o `concatenated.csv` para o Drive só em pasta restrita aos quatro integrantes, e não commitar o arquivo nem partes dele.

## 5. Parâmetros

Medidos nas formas dos tensores publicados (`contar_parametros.py`, saída em `parametros.txt`). Conta embeddings, encoder e o pooler, quando ele vem no modelo publicado. Ficam de fora as cabeças de pré-treino (MLM) e, no mDeBERTa, os pesos duplicados com sufixo `_weight`.

| Família | Modelo base | Base | Híbrido k = 4 | Aumento | Híbrido k = 12 |
|---|---|---|---|---|---|
| BERT | BERTimbau-base | 108.923.136 | 146.702.592 | +34,7% | 222.261.504 |
| RoBERTa | XLM-RoBERTa-base | 278.043.648 | 315.823.104 | +13,6% | 391.382.016 |
| DeBERTa | mDeBERTa-v3-base | 278.611.968 | 316.391.424 | +13,6% | 391.950.336 |

- Os três têm a mesma FFN: 768 → 3072 → 768, ou seja, 4.722.432 parâmetros por camada (56.669.184 nas 12).
- Híbrido k = 4: 2 cópias extras em 4 camadas = +37.779.456 parâmetros, o mesmo valor nas três famílias.
- O BERTimbau tem menos parâmetros porque o vocabulário é pequeno (29.794 *tokens* contra ~250 mil dos outros dois); por isso o aumento relativo do híbrido é maior nele.
- Não inclui a cabeça de classificação, criada no ajuste: 1.538 parâmetros no BERT e 592.130 no RoBERTa e no DeBERTa (camada densa 768 × 768 mais a saída). No RoBERTa, a conta inclui o pooler publicado (590.592), que o classificador não usa.

## 6. Estrutura

- Pastas no Drive do grupo: `dados/`, `especialistas/`, `resultados/`, `relatorio/`, `slides/`.
- Planilha: `Tabelas_1_e_2.xlsx`, com as abas Tabela 1, Tabela 2 e Parâmetros.
