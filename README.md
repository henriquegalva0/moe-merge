# Fundir ou especializar?

**Conflito entre pesos como critério para um MoE híbrido em três famílias de *encoders***

Treinamos especialistas em domínios diferentes e os combinamos. Algumas camadas são fundidas (*model merging*) e outras ficam separadas, como em um *Mixture of Experts* (MoE). Testamos se o conflito entre os pesos indica quais camadas separar.

**Pergunta:** o conflito entre pesos indica quais camadas especializar, de forma consistente entre BERT, RoBERTa e DeBERTa?

## Estrutura do repositório

```
moe-merge/
├── data/
│   └── main/
│       └── concatenated.csv     # dados brutos do Kaggle (não versionar)
├── docs/
│   ├── steps/
│   │   ├── etapa-1.md           # Etapa A: piloto (seed 0), roteador, scripts de IC e figuras
│   │   ├── etapa-2.md           # Etapa B: rodadas completas (seeds 0–2) e primeiros textos
│   │   └── etapa-3.md           # Etapa C: teste das hipóteses, relatório e slides
│   ├── relatorio.placeholder    # lugar do relatório final
│   └── slides.placeholder       # lugar dos slides
├── scripts/
│   ├── src/
│   │   ├── router.py            # roteador TF-IDF + regressão logística → rotas.csv
│   │   ├── bootstrap.py         # Macro-F1, H1–H3 e IC de 95% → linha da Tabela 2
│   │   ├── figures.py           # Figura 1 (conflito por camada) e Figura 2 (Macro-F1)
│   │   └── tabelas.py           # Tabelas 1 e 2 com as decisões → tabelas.md
│   ├── rodar_tudo.sh            # roda o estudo inteiro, na ordem de "Como rodar"
│   └── train/
│       ├── test/                # piloto de cada família (Etapa A)
│       │   ├── t_bertimbau.py
│       │   ├── t_xlmroberta.py
│       │   └── t_mdeberta.py
│       └── main/                # rodadas completas de cada família (Etapa B)
│           ├── m_bertimbau.py
│           ├── m_xlmroberta.py
│           └── m_mdeberta.py
├── tests/                       # testes de bootstrap.py e figures.py
├── requirements.txt
└── README.md
```

- **`docs/steps/`**: o plano de trabalho por etapa, com responsáveis, regras comuns (divisão dos dados, configuração de treino, sorteios, nomes das configurações) e entregas.
- **`scripts/train/`**: um script por família (`bertimbau`, `xlmroberta`, `mdeberta`). Os de `test/` rodam o piloto; os de `main/` treinam os especialistas, calculam o conflito, fazem a fusão e geram as predições.
- **`scripts/src/`**: ferramentas compartilhadas entre as famílias.

**Saídas** (combinadas na Etapa A; ficam no Drive, não no repositório):

| Arquivo | Gerado por | Colunas |
|---|---|---|
| `preds_<familia>.csv` | `scripts/train/` | `seed, config, dominio, idx, y, pred` |
| `conflito_<familia>.csv` | `scripts/train/` | `seed, camada, conflito` |
| `rotas.csv` | `router.py` | `dominio, idx, dominio_previsto` |
| `especialistas/<familia>/seed<s>/<dominio>.pt` | `scripts/train/` | pesos em fp16 |

`<familia>` é `bert`, `roberta` ou `deberta`; `<dominio>` é `b2w`, `apps` ou `movies`.

## Como rodar

Precisa de GPU NVIDIA (cerca de 12 GB) e uns 15 GB livres em disco. Rode tudo da raiz do repositório.

Tudo de uma vez, nesta ordem: `bash scripts/rodar_tudo.sh`. Ele grava um log por passo em `logs/` e, se parar, continua de onde parou ao rodar de novo. No fim, junta em `para_o_drive/` o que vai para o Drive do grupo.

1. Instalar: `pip install -r requirements.txt`. No Windows, instale antes o PyTorch com CUDA pelo comando de [pytorch.org](https://pytorch.org/get-started/locally/).
2. Colocar o `concatenated.csv` (Kaggle ou Drive do grupo) em `data/main/`.
3. Roteador: `python scripts/src/router.py` gera `rotas.csv`.
4. Pilotos (seed 0): `python scripts/train/test/t_<modelo>.py` para `bertimbau`, `xlmroberta` e `mdeberta`. Cada um mostra `k12 − k0` na validação; anote os três.
5. Rodadas completas: `python scripts/train/main/m_<modelo>.py`. Elas usam os especialistas da seed 0 já salvos pelo piloto. Se pararem no meio, rode de novo: especialista salvo não é treinado outra vez.
6. Tabela 2: `python scripts/src/bootstrap.py preds_<familia>.csv conflito_<familia>.csv rotas.csv` para cada família. As Tabelas 1 e 2 completas, com a linha Decisão: `python scripts/src/tabelas.py` gera `tabelas.md` e preenche a planilha `Tabelas_1_e_2.xlsx`.
7. Figuras: `python scripts/src/figures.py .`
8. Testes: `pytest tests`.

Se a *loss* virar NaN em fp16, o script treina aquele especialista de novo sem fp16. As saídas ficam na raiz e não vão para o git.

## Dados

- **X:** texto de uma avaliação em português.
- **Y:** sentimento. 0 = negativo (1–2 estrelas), 1 = positivo (4–5 estrelas). Avaliações de 3 estrelas são excluídas.
- **Domínios:** produtos (B2W), filmes (UTLC-Movies) e aplicativos (UTLC-Apps).
- **Por domínio:** 20 mil textos de treino, 2 mil de validação e 5 mil de teste, com classes balanceadas e sem duplicatas.
- **Fonte:** "concatenated.csv" em [ptbr-sentiment-analysis-datasets](https://www.kaggle.com/datasets/fredericods/ptbr-sentiment-analysis-datasets), no Kaggle.

## Modelos

| Família | Modelo base | Pré-treino |
|---|---|---|
| BERT | BERTimbau-base | Português |
| RoBERTa | XLM-RoBERTa-base | Multilíngue |
| DeBERTa | mDeBERTa-v3-base | Multilíngue |

## Termos

| Termo | Significado |
|---|---|
| Especialista | Modelo ajustado (*fine-tuning*) em um único domínio |
| FFN | Bloco *feed-forward* de cada uma das 12 camadas |
| Vetor de tarefa | Especialista menos modelo base |
| *Model merging* | Combinação de pesos; aqui, média linear |
| MoE híbrido | FFNs separadas em algumas camadas, o resto fundido |
| Roteador | Escolhe qual especialista usar em cada texto |
| Ablação | Alterar um componente e medir o efeito |

## Pipeline

1. **Dados:** limpar, rotular e dividir em treino, validação e teste.
2. **Especialistas:** um por domínio e família, todos com o mesmo modelo base e a mesma inicialização da cabeça de classificação. AdamW, *cross-entropy*, *learning rate* 2e-5, *weight decay* 0,01, *batch size* 32, até 3 épocas, 128 *tokens*.
3. **Conflito:** em cada camada, `1 − cosseno` entre os vetores de tarefa das FFNs, na média dos três pares de especialistas.
4. **Fusão:** média linear dos três especialistas (k = 0).
5. **Híbrido:** em k camadas, restaurar as três FFNs originais. Atenção, *embeddings* e cabeça de classificação continuam fundidos.
6. **Roteador:** regressão logística sobre TF-IDF prevê o domínio e ativa um especialista por texto (*top-1*). Treinado uma vez por *seed* e usado nas três famílias.
7. **Avaliação:** o teste só é usado depois que todas as escolhas estão fixadas.

> Exemplo: com k = 4, um texto sobre filme usa a FFN do especialista em filmes nas 4 camadas escolhidas e os pesos fundidos no resto.

## Experimentos

| Experimento | Execução | Responde |
|---|---|---|
| Extremos | k = 0 e k = 12 (todas as FFNs separadas) | Quanto se ganha ao especializar? |
| Camada por camada | Separar uma das 12 camadas por vez (validação) | H1 |
| Seleção | k = 4: maior conflito, menor conflito e 5 sorteios (teste) | H2 |
| Recuperação | k = 4 por maior conflito contra os extremos (teste) | H3 |

## Hipóteses

- **H1:** Spearman ≥ 0,5 entre o conflito da camada e o ganho de Macro-F1 ao separá-la.
- **H2:** com k = 4, maior conflito supera a média dos sorteios em ≥ 1 p.p. de Macro-F1.
- **H3:** com k = 4, o híbrido recupera ≥ 90% do ganho entre k = 0 e k = 12.

## Métricas e decisão

- **Macro-F1:** média do F1 das duas classes, por domínio e depois entre domínios.
- **Recuperação** = (F1<sub>k=4</sub> − F1<sub>k=0</sub>) / (F1<sub>k=12</sub> − F1<sub>k=0</sub>).
  Exemplo ilustrativo: 0,86 (k = 0), 0,91 (k = 12) e 0,906 (k = 4) dão 92%.
- 3 *seeds* e IC de 95% por *bootstrap* pareado sobre os textos.
- Se o IC cruzar o limiar, o resultado é inconclusivo. H1 é exploratória, pois há só 12 camadas.
- Uma hipótese só generaliza se for confirmada nas três famílias.
- Reportar também o número de parâmetros e o acerto do roteador.

## Piloto e custo

Começar com 1 *seed* (9 treinamentos). Prosseguir se k = 12 superar k = 0 em ≥ 2 p.p. na validação em cada família; caso contrário, rever os domínios. O estudo completo exige 27 treinamentos de especialistas.

## Resultados

**Tabela 1.** Macro-F1 no teste (média ± desvio-padrão entre *seeds*).

| Família | k = 0 | k = 4 maior | k = 4 menor | k = 4 sorteio | k = 12 |
|---|---|---|---|---|---|
| BERT | | | | | |
| RoBERTa | | | | | |
| DeBERTa | | | | | |

**Tabela 2.** Teste das hipóteses (valor e IC de 95%).

| Família | H1: Spearman | H2: diferença (p.p.) | H3: recuperação (%) | Roteador: acerto (%) |
|---|---|---|---|---|
| BERT | | | | |
| RoBERTa | | | | |
| DeBERTa | | | | |
| **Decisão** | | | | — |

## Limitações

As conclusões se restringem a três *encoders*, uma tarefa e um idioma. Os modelos diferem no pré-treino (português ou multilíngue). Separar apenas as FFNs pode não preservar especializações presentes na atenção.
