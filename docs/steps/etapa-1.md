# Etapa A: piloto e preparação

**Objetivo:** cada família roda o piloto (seed 0) e as ferramentas das próximas etapas ficam prontas.

| Pessoa | Alvo | Foco |
|---|---|---|
| Rafael | BERTimbau-base | piloto + roteador |
| Pedro | XLM-RoBERTa-base | piloto + script de bootstrap |
| Henrique | mDeBERTa-v3-base | piloto + script de figuras |
| Sandro | Documentação | dados, licenças, estrutura |

## Regras (todas as etapas)

### Divisão dos dados
Cada pessoa gera a própria divisão. O mesmo código e a mesma semente garantem conjuntos idênticos.

```python
df = pd.read_csv('concatenated.csv', low_memory=False).dropna(subset=['review_text', 'polarity'])
D = {d: df[df[DOM].str.contains(d, case=False)].drop_duplicates('review_text')
        .groupby('polarity').sample(13500, random_state=0).sample(frac=1, random_state=0)
        .astype({'polarity': int}).reset_index(drop=True)
     for d in ['b2w', 'apps', 'movies']}
# treino: D[d].iloc[:20000] | validação: D[d].iloc[20000:22000] | teste: D[d].iloc[22000:]
```

- `DOM` é a coluna de domínio do CSV.
- `idx` é a posição do texto em `D[d]`, depois do `reset_index`.
- O `dropna` em `polarity` remove as avaliações de 3 estrelas.

### Configuração de treino
AdamW, *cross-entropy*, *learning rate* 2e-5, *weight decay* 0,01, *batch size* 32, até 3 épocas, 128 *tokens*.

Use `torch.manual_seed(seed)` antes de carregar o modelo base. Assim, os 3 especialistas de uma seed partem da mesma cabeça de classificação.

### Sorteios
As camadas sorteadas são as mesmas em todas as famílias: `np.random.default_rng(s).choice(12, 4, replace=False)`, com `s` de 0 a 4.

### Nomes das configurações

| `config` | Conjunto | Roteamento |
|---|---|---|
| `camada0` … `camada11` | validação | domínio verdadeiro |
| `k0`, `k12`, `k4_maior`, `k4_menor`, `k4_sorteio0` … `k4_sorteio4`, `especialista` | teste | roteador (`rotas.csv`) |

### Arquivos de saída

| Arquivo | Colunas |
|---|---|
| `preds_<familia>.csv` | `seed, config, dominio, idx, y, pred` |
| `conflito_<familia>.csv` | `seed, camada, conflito` |
| `rotas.csv` | `dominio, idx, dominio_previsto` |

Use `<familia>` = `bert`, `roberta` ou `deberta`, e `dominio` = `b2w`, `apps` ou `movies`.

### Armazenamento
Salve cada especialista em fp16, no próprio Drive: `especialistas/<familia>/seed<s>/<dominio>.pt`.

---

## Rafael: piloto BERTimbau e roteador

1. Gerar a divisão dos dados.
2. Treinar os 3 especialistas (seed 0) e salvar cada um assim que terminar.
3. Calcular o conflito por camada: `1 − cosseno` entre os vetores de tarefa das FFNs, na média dos 3 pares. Salvar em `conflito_bert.csv`.
4. Na validação, com o domínio verdadeiro, comparar a fusão total (`k0`) com todas as FFNs separadas (`k12`). Anotar a diferença de Macro-F1.
5. **Roteador:** uma regressão logística sobre TF-IDF, treinada nos 60 mil textos de treino para prever o domínio.
   - Prever o domínio dos 15 mil textos de teste e salvar em `rotas.csv`.
   - Anotar o acerto.
   - A divisão é fixa, então o roteador é o mesmo para as 3 seeds e as 3 famílias.

**Entrega:** piloto BERT (ganho `k12 − k0`), `rotas.csv` e acerto do roteador.

## Pedro: piloto XLM-RoBERTa e script de bootstrap

1. Passos 1 a 4 do Rafael, com o XLM-RoBERTa e o arquivo `conflito_roberta.csv`.
2. **Script de IC:** recebe um `preds_<familia>.csv` e devolve uma linha da Tabela 2.
   - Macro-F1 por domínio, depois a média entre domínios e entre seeds.
   - **H1:** Spearman entre o conflito médio da camada e o ganho `camadaX − k0` na validação.
   - **H2:** `k4_maior` menos a média de `k4_sorteio0` … `k4_sorteio4`, em pontos percentuais.
   - **H3:** recuperação = `(k4_maior − k0) / (k12 − k0)`.
   - **IC de 95%:** 1.000 reamostragens dos textos (pares `dominio, idx`). Na mesma reamostragem, os textos sorteados são os mesmos em todas as configurações, por isso o bootstrap é pareado.
3. Testar o script com um CSV falso no formato combinado.

**Entrega:** piloto RoBERTa e script de IC testado.

## Henrique: piloto mDeBERTa e script de figuras

1. Passos 1 a 4 do Rafael, com o mDeBERTa e o arquivo `conflito_deberta.csv`. Se a *loss* virar NaN, desligar o fp16.
2. **Script de figuras**, testado com dados falsos:
   - **Figura 1:** conflito por camada, uma linha por família, média entre seeds.
   - **Figura 2:** Macro-F1 em `k0`, `k4_maior` e `k12`, agrupado por família.

**Entrega:** piloto DeBERTa e script de figuras testado.

## Sandro: Documentação, dados e estrutura

1. Baixar o `concatenated.csv` do Kaggle (*fredericods/ptbr-sentiment-analysis-datasets*) e subir no Drive do grupo.
2. Informar a todos o nome da coluna de domínio e os valores dela.
3. Contar os textos por domínio e classe, já sem duplicatas e sem polaridade vazia. Confirmar que há pelo menos 13.500 por classe em cada domínio.
4. Verificar as licenças: B2W, UTLCorpus, BERTimbau, XLM-RoBERTa e mDeBERTa. Anotar como citar cada um.
5. Criar as pastas no Drive (`dados/`, `especialistas/`, `resultados/`, `relatorio/`, `slides/`) e a planilha com as Tabelas 1 e 2 em branco.
6. Anotar o número de parâmetros dos 3 modelos.

**Entrega:** dados conferidos, contagens, licenças, pastas e planilha.

---

## Encerramento da etapa

Conferir se `k12` supera `k0` em pelo menos 2 p.p. na validação, em cada família. Se uma família não passar, seguir mesmo assim e registrar o resultado: nesse caso, H3 fica instável.