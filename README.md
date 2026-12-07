# Fundir ou especializar?

**Conflito entre pesos como critério para um MoE híbrido em três famílias de *encoders***

Treinamos especialistas em domínios diferentes e os combinamos. Algumas camadas são fundidas (*model merging*) e outras ficam separadas, como em um *Mixture of Experts* (MoE). Testamos se o conflito entre os pesos indica quais camadas separar.

**Pergunta:** o conflito entre pesos indica quais camadas especializar, de forma consistente entre BERT, RoBERTa e DeBERTa?

## Dados

- **X:** texto de uma avaliação em português.
- **Y:** sentimento. 0 = negativo (1–2 estrelas), 1 = positivo (4–5 estrelas). Avaliações de 3 estrelas são excluídas.
- **Domínios:** produtos (B2W), filmes (UTLC-Movies) e aplicativos (UTLC-Apps).
- **Por domínio:** 20 mil textos de treino, 2 mil de validação e 5 mil de teste, com classes balanceadas e sem duplicatas.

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
