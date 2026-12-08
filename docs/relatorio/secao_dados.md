# Dados

Usamos avaliações de usuários em português brasileiro reunidas no arquivo `concatenated.csv` do conjunto *ptbr-sentiment-analysis-datasets* (Souza & Souza Filho, 2021), disponível no Kaggle. O conjunto combina cinco corpora; destes, usamos três domínios:

| Domínio | Corpus de origem | Licença de origem |
|---|---|---|
| Produtos (b2w) | B2W-Reviews01 (Real et al., 2019) | CC BY-NC-SA 4.0 |
| Aplicativos (apps) | UTLC-Apps (Sousa et al., 2019) | não declarada |
| Filmes (movies) | UTLC-Movies (Sousa et al., 2019) | não declarada |

## Variáveis

- **X:** o texto da avaliação (`review_text`).
- **Y:** o sentimento (`polarity`). 0 = negativo (1–2 estrelas), 1 = positivo (4–5 estrelas). Avaliações de 3 estrelas não têm rótulo e são removidas.
- **Domínio:** a coluna `dataset`, com os valores `b2w`, `utlc_apps` e `utlc_movies`.

## Limpeza e divisão

A limpeza segue a mesma receita nas três famílias e nas três seeds, para que todos trabalhem com conjuntos idênticos:

1. Remover linhas sem texto ou sem polaridade.
2. Separar por domínio e remover textos duplicados dentro de cada domínio (`drop_duplicates('review_text')`).
3. Amostrar 13.500 textos por classe em cada domínio, com `random_state=0`, e embaralhar.
4. Dividir na ordem: as primeiras 20.000 linhas para treino, as 2.000 seguintes para validação e as 5.000 últimas para teste.

Como a amostra tem 13.500 textos por classe e é embaralhada antes da divisão, cada divisão fica com cerca de metade de cada classe, mas não exatamente.

## Contagens

Depois da limpeza (sem duplicatas e sem polaridade vazia):

| Domínio | Negativos | Positivos | Total |
|---|---|---|---|
| Produtos | 34.429 | 79.226 | 113.655 |
| Aplicativos | 206.719 | 538.403 | 745.122 |
| Filmes | 129.960 | 981.748 | 1.111.708 |

Os três domínios têm pelo menos 13.500 textos por classe, o mínimo necessário para a amostra. As classes são desbalanceadas na fonte: em filmes, só 12% das avaliações são negativas; em produtos, 30%. A amostragem por classe corrige isso dentro do estudo, mas significa que o modelo vê uma proporção de classes que não existe nos dados reais.

## Divisão final

| Divisão | Por domínio | Total (3 domínios) |
|---|---|---|
| Treino | 20.000 | 60.000 |
| Validação | 2.000 | 6.000 |
| Teste | 5.000 | 15.000 |

O teste só é usado depois que todas as escolhas estão fixadas.
