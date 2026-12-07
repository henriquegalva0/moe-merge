# Etapa C: análise e entrega

**Objetivo:** decidir as hipóteses, fechar o relatório e os slides e entregar.

**Depende da Etapa B:** os 3 `preds_<familia>.csv` validados, os 3 `conflito_<familia>.csv` e os textos de Métodos, Introdução e Dados.

## Rafael: teste das hipóteses

1. Rodar o script de IC da Etapa A em cada `preds_<familia>.csv`.
2. Preencher a **Tabela 1**: Macro-F1 no teste, média ± desvio-padrão entre seeds, para `k0`, `k4_maior`, `k4_menor`, a média dos `k4_sorteio` e `k12`.
3. Preencher a **Tabela 2**: valor e IC de 95% de H1, H2 e H3 por família, mais o acerto do roteador.
4. Decidir cada hipótese por família:
   - **confirmada:** o IC inteiro está acima do limiar (H1 ≥ 0,5; H2 ≥ 1 p.p.; H3 ≥ 90%);
   - **refutada:** o IC inteiro está abaixo;
   - **inconclusiva:** o IC cruza o limiar.
5. Linha **Decisão**: a hipótese só generaliza se for confirmada nas 3 famílias. H1 é sempre exploratória, pois há apenas 12 camadas.

**Entrega:** Tabelas 1 e 2 com as decisões.

## Pedro: texto final do relatório

1. **Resultados:** descrever as Tabelas 1 e 2 e as figuras, sem interpretar.
2. **Discussão:** o que os resultados dizem sobre a pergunta; onde as famílias concordam ou divergem; possível efeito do pré-treino (português ou multilíngue).
3. **Limitações:** três *encoders*, uma tarefa, um idioma; diferença de pré-treino; separar só as FFNs pode não preservar especializações da atenção; desvios do plano registrados em Métodos.
4. **Resumo** (passo 10 do template do Neuromatch): fenômeno, pergunta, hipóteses, método, resultados, conclusão e limitações.

**Entrega:** relatório completo em texto.

## Henrique: figuras e slides finais

1. Rodar o script de figuras com os dados reais.
2. Completar os slides com:
   - Figuras 1 e 2;
   - Tabela 2 resumida, com as decisões;
   - um slide de conclusão com a resposta à pergunta;
   - um slide de limitações.
3. Dividir os slides entre os 4 para a apresentação.

**Entrega:** slides finais.

## Sandro: fechamento e entrega

1. Passar os números das Tabelas 1 e 2 e as figuras para o relatório.
2. Conferir se cada número dos slides é igual ao das tabelas.
3. Revisar ortografia, numeração de tabelas e figuras e referências citadas no texto.
4. Exportar o relatório em PDF e fazer a entrega.
5. Cronometrar o ensaio e anotar quem passou do tempo.

**Entrega:** relatório e slides entregues.

---

## Encerramento

Apresentação, com ajustes finais nos slides.