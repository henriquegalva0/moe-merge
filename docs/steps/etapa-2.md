# Etapa B: rodadas completas

**Objetivo:** gerar todas as predições das 3 famílias nas 3 seeds. Em paralelo, escrever as primeiras partes do relatório e dos slides.

**Depende da Etapa A:** `rotas.csv`, especialistas da seed 0 e combinados de formato.

## Rafael, Pedro e Henrique: rodadas da própria família

Cada um faz o mesmo trabalho na sua família: Rafael no BERTimbau, Pedro no XLM-RoBERTa e Henrique no mDeBERTa.

1. Treinar os especialistas das seeds 1 e 2 (6 treinamentos). Salvar cada um ao terminar.
2. Para cada seed (0, 1 e 2):
   - calcular o conflito por camada e acrescentar a `conflito_<familia>.csv`;
   - fazer a fusão linear dos 3 especialistas.
3. **Validação**, com o domínio verdadeiro: rodar `camada0` … `camada11`, separando uma camada por vez.
4. **Teste**, com o roteador (`rotas.csv`):
   - `k0`: tudo fundido;
   - `k12`: todas as FFNs separadas;
   - `k4_maior` e `k4_menor`: as 4 camadas de maior e de menor conflito da seed;
   - `k4_sorteio0` … `k4_sorteio4`: camadas sorteadas conforme o combinado;
   - `especialista`: o especialista inteiro escolhido pelo roteador.
5. Exportar `preds_<familia>.csv` com as seeds 0, 1 e 2. A seed 0 entra aqui também, porque na Etapa A ela só foi avaliada nos extremos da validação.

**Entrega:** `preds_<familia>.csv` e `conflito_<familia>.csv` completos.

## Tarefas de escrita durante o treino

| Pessoa | Tarefa | Conteúdo |
|---|---|---|
| Rafael | **Seção Métodos** | Pipeline, configuração de treino, fórmula do conflito, roteador, configurações, métricas, bootstrap. Registrar desvios do plano, como o roteador único. |
| Pedro | **Introdução e revisão de literatura** | Problema, *model merging* (média, *task arithmetic*, TIES, SLERP), MoE e Branch-Train-MiX, análise de sentimento em português. Fechar com a pergunta e as hipóteses. |
| Henrique | **Slides, 1ª versão** | Título, motivação, pergunta, dados (X e Y), modelos, diagrama do pipeline, hipóteses, métricas. Deixar os slides de resultados em branco. |

## Sandro: conferência e textos de apoio

1. Conferir cada `preds_<familia>.csv` que chegar:
   - colunas e nomes de `config` iguais aos combinados;
   - **número de linhas:** 216 mil na validação (3 seeds × 12 configurações × 6 mil textos) e 450 mil no teste (3 seeds × 10 configurações × 15 mil textos);
   - nenhum valor vazio, com `y` e `pred` apenas 0 ou 1;
   - o mesmo `y` para um mesmo `dominio, idx` em todas as configurações.
2. Avisar o responsável de qualquer problema logo que encontrar.
3. Preencher a tabela de parâmetros: modelo base e híbrido com k = 4 (base mais 2 cópias extras das FFNs em 4 camadas).
4. Formatar as referências levantadas na Etapa A.
5. Escrever a seção de **Dados** com as contagens da Etapa A.

**Entrega:** CSVs validados, tabela de parâmetros, referências e seção de Dados.