# Métodos

## Visão geral

Para cada família de *encoder*, treinamos um especialista por domínio (produtos, aplicativos e filmes) a partir do mesmo ponto de partida. Em seguida, medimos o conflito entre os pesos dos especialistas em cada camada, fundimos os três por média (Wortsman et al., 2022) e montamos modelos híbridos em que algumas camadas mantêm uma FFN por domínio, como no Branch-Train-MiX (Sukhbaatar et al., 2024), mas só em parte das camadas. Um roteador escolhe qual especialista atende cada texto. O mesmo procedimento é repetido em 3 *seeds* e nas 3 famílias, e as configurações são comparadas pelo Macro-F1, com intervalos de confiança por *bootstrap* pareado.

O fluxo para uma família e uma *seed*:

1. Carregar o modelo pré-treinado com a cabeça de classificação sorteada pela *seed* (θ₀).
2. Treinar os 3 especialistas a partir de θ₀ (θ_b2w, θ_apps, θ_movies) e salvá-los.
3. Calcular o conflito de cada uma das 12 camadas.
4. Fundir os 3 especialistas por média (θ̄).
5. Avaliar as configurações: na validação, com o domínio verdadeiro; no teste, com o domínio previsto pelo roteador.

## Modelos

Usamos as versões *base* de três famílias: BERTimbau (Souza, Nogueira e Lotufo, 2020; `neuralmind/bert-base-portuguese-cased`), XLM-RoBERTa (Conneau et al., 2020; `FacebookAI/xlm-roberta-base`) e mDeBERTa-v3 (He, Gao e Chen, 2023; `microsoft/mdeberta-v3-base`). As três têm 12 camadas no *encoder*, dimensão oculta 768 e a mesma FFN em cada camada: uma camada linear de 768 para 3.072 (`intermediate.dense`) e outra de 3.072 para 768 (`output.dense`), com 4.722.432 parâmetros por camada. Sobre o *encoder*, usamos a cabeça de classificação padrão de cada família na biblioteca Transformers, com duas saídas. A contagem de parâmetros de cada modelo e dos híbridos está na seção de Dados e em `docs/parametros.txt`.

## Treino dos especialistas

Cada especialista é ajustado em um único domínio, com os 20 mil textos de treino desse domínio. A configuração é a mesma nas três famílias:

| Item | Valor |
|---|---|
| Otimizador | AdamW (β₁ = 0,9; β₂ = 0,999; ε = 10⁻⁸), *weight decay* de 0,01 em todos os parâmetros |
| *Learning rate* | 2 × 10⁻⁵, constante (sem aquecimento nem decaimento) |
| Perda | entropia cruzada |
| Lote | 32 textos, embaralhados a cada época |
| Épocas | 3 completas (1.875 passos); usamos os pesos do fim do treino |
| Tamanho do texto | até 128 *tokens*; os mais longos são cortados |
| Precisão | mista (fp16), com *GradScaler*; se a perda virar NaN, o especialista é treinado de novo em fp32 |
| Pesos | carregados em fp32 (o mDeBERTa é publicado em fp16 e é convertido ao carregar, sem mudar nenhum valor) |

**Mesmo ponto de partida.** A cabeça de classificação não vem do pré-treino e é criada com valores aleatórios. Antes de carregar o modelo, fixamos a *seed* com `torch.manual_seed(seed)`. Assim, os três especialistas de uma *seed* partem exatamente dos mesmos pesos (θ₀), inclusive da mesma cabeça. Isso é necessário para que a média dos pesos faça sentido. A ordem dos lotes também vem dessa *seed*. As *seeds* 0, 1 e 2 mudam a cabeça inicial e a ordem dos lotes (no XLM-RoBERTa, 0, 2 e 3; ver o desvio 6).

Cada especialista é salvo em fp16 (`especialistas/<familia>/seed<s>/<dominio>.pt`) assim que termina e é lido de volta em fp32 para as contas seguintes.

## Conflito entre pesos

O vetor de tarefa (Ilharco et al., 2023) de um especialista na camada *i* é o quanto a FFN dessa camada mudou no ajuste:

τ_d⁽ⁱ⁾ = θ_d⁽ⁱ⁾ − θ₀⁽ⁱ⁾

Nele entram os quatro tensores da FFN (pesos e vieses de `intermediate.dense` e de `output.dense`), achatados e concatenados em um único vetor de cerca de 4,7 milhões de números. O *LayerNorm* que vem depois da FFN não entra, porque ele fica fundido como a atenção. O conflito da camada é a média, nos três pares de domínios, de 1 menos a similaridade do cosseno:

conflito⁽ⁱ⁾ = ⅓ · Σ₍ₐ,ᵦ₎ [1 − cos(τₐ⁽ⁱ⁾, τᵦ⁽ⁱ⁾)],  com (a, b) ∈ {(b2w, apps), (b2w, movies), (apps, movies)}

O cosseno vai de −1 a 1, e o conflito vai de 0 a 2. Conflito perto de 0 indica que os especialistas mudaram a camada na mesma direção; perto de 1, em direções sem relação. Calculamos o conflito separadamente em cada *seed*.

## Fusão e MoE híbrido

**Fusão (k = 0).** θ̄ é a média simples dos três especialistas em todos os parâmetros: *embeddings*, atenção, *LayerNorm*, FFNs e cabeça de classificação.

**Híbrido.** Dado um conjunto S de k camadas, o modelo usado para um texto atribuído ao domínio *d* tem os pesos de θ̄, exceto as FFNs das camadas em S, que voltam a ser as do especialista *d*. Atenção, *embeddings* e cabeça continuam fundidos. Com k = 12, todas as FFNs são separadas. O roteamento é *top-1* (Fedus, Zoph e Shazeer, 2022), mas por texto, e não por *token*: cada texto usa um único especialista. Na implementação, os textos são agrupados pelo domínio atribuído, e cada grupo é avaliado com o modelo montado para aquele domínio. Com roteamento *top-1*, isso é equivalente ao MoE.

## Roteador

O roteador prevê o domínio de um texto. Ele é uma regressão logística multinomial sobre TF-IDF de palavras e pares de palavras (termos que aparecem em pelo menos 2 textos de treino; frequência sublinear, 1 + log). Foi treinado com os 60 mil textos de treino, tendo o domínio como rótulo. O parâmetro de regularização C foi escolhido pelo acerto na validação entre 0,3; 1; 3; 10 e 30 (em empate, o menor). Depois disso, o roteador previu o domínio dos 15 mil textos de teste (`rotas.csv`). Reportamos o acerto no teste com IC de 95% por *bootstrap* sobre os textos.

## Configurações avaliadas

| Configuração | Camadas com FFN separada | Conjunto | Domínio usado |
|---|---|---|---|
| `camada0` … `camada11` | só a camada indicada | validação (6 mil) | verdadeiro |
| `k0` | nenhuma (fusão total) | teste (15 mil) | roteador |
| `k12` | todas | teste | roteador |
| `k4_maior` | as 4 de maior conflito da *seed* | teste | roteador |
| `k4_menor` | as 4 de menor conflito da *seed* | teste | roteador |
| `k4_sorteio0` … `k4_sorteio4` | 4 sorteadas | teste | roteador |
| `especialista` | o especialista inteiro, sem fusão | teste | roteador |

Os sorteios são os mesmos em todas as famílias e *seeds* (`np.random.default_rng(s).choice(12, 4, replace=False)`, com *s* de 0 a 4). As camadas sorteadas, numeradas de 0 a 11, são: {3, 5, 6, 7}, {4, 5, 8, 11}, {1, 2, 3, 7}, {0, 1, 2, 7} e {6, 9, 10, 11}. Todas as predições usam os pesos em fp32 e a classe de maior *logit*.

**Piloto.** Antes das rodadas completas, cada família rodou a *seed* 0 e comparou `k0` com `k12` na validação, usando o domínio verdadeiro. O critério combinado foi seguir se `k12` superasse `k0` em pelo menos 2 p.p. de Macro-F1. Se alguma família ficasse abaixo, o estudo seguiria mesmo assim, registrando o resultado.

## Métricas

**Macro-F1.** Em cada domínio, calculamos o F1 de cada classe e tiramos a média das duas. Depois, tiramos a média entre os três domínios e, por fim, entre as três *seeds*.

**Hipóteses:**

- **H1** (validação): correlação de Spearman entre o conflito da camada (média das 3 *seeds*) e o Macro-F1 de `camadaX`. Usamos o Macro-F1 de `camadaX` diretamente: o ganho em relação a `k0` é esse valor menos uma constante, e a ordem das camadas, a única coisa que o Spearman considera, é a mesma.
- **H2** (teste): Macro-F1 de `k4_maior` menos a média dos 5 sorteios, em pontos percentuais.
- **H3** (teste): recuperação = (F1 de `k4_maior` − F1 de `k0`) / (F1 de `k12` − F1 de `k0`). Ela só é definida quando `k12` supera `k0`.

## Intervalos de confiança e decisão

Usamos *bootstrap* pareado (Koehn, 2004; Berg-Kirkpatrick, Burkett e Klein, 2012; Dror et al., 2018) com 1.000 reamostras. Cada reamostra sorteia, com reposição, os textos do conjunto avaliado (pares `dominio, idx`). Em uma mesma reamostra, os textos sorteados são os mesmos em todas as configurações e *seeds*; por isso, as comparações entre configurações são pareadas. Em cada reamostra, calculamos o Macro-F1 de cada *seed* e configuração, tiramos a média entre as *seeds* e só então a estatística da hipótese. O IC de 95% vai do percentil 2,5 ao 97,5. A estimativa pontual é a dos dados originais. Uma reamostra em que a recuperação fica indefinida conta contra a hipótese, alargando o IC.

Limiares: H1 ≥ 0,5; H2 ≥ 1 p.p.; H3 ≥ 90%. Uma hipótese é **confirmada** em uma família se todo o IC está acima do limiar, **refutada** se todo o IC está abaixo e **inconclusiva** se o IC cruza o limiar. Ela generaliza neste estudo apenas se for confirmada nas três famílias. H1 é tratada como exploratória, pois cada família tem só 12 camadas.

## Implementação e reprodução

Os scripts estão em `scripts/`: `router.py` (roteador), `train/test/t_<modelo>.py` (pilotos), `train/main/m_<modelo>.py` (rodadas completas), `bootstrap.py` (H1, H2 e H3), `tabelas.py` (Tabelas 1 e 2, em `tabelas.md` e na planilha `Tabelas_1_e_2.xlsx`) e `figures.py` (figuras). O `scripts/rodar_tudo.sh` executa tudo nessa ordem. Os scripts de treino das três famílias são iguais, exceto pelo nome do modelo e da família. Tudo rodou em uma NVIDIA GeForce RTX 3090 (24 GB), com Python 3.12.3, PyTorch 2.15.0 (CUDA 13.2), Transformers 5.27.0, scikit-learn 1.9.1 e pandas 3.1.2. A rodada completa (testes, roteador, 3 pilotos, 3 rodadas completas, tabelas e figuras) levou 2 h 16 min. O início e o fim da rodada extra do XLM-RoBERTa (desvio 6) estão em `logs/ambiente.txt`.

## Desvios do plano e decisões não fixadas

1. **Roteador único.** O plano previa um roteador por *seed*. Como a divisão dos dados é fixa e o treino do roteador é determinístico, retreiná-lo por *seed* daria o mesmo modelo. Usamos o mesmo `rotas.csv` nas 3 *seeds* e nas 3 famílias.
2. **Agenda do *learning rate*.** O plano fixava o otimizador, a *learning rate* e o *weight decay*, mas não a agenda. Usamos a *learning rate* constante, sem aquecimento e sem corte do gradiente, com o *weight decay* aplicado a todos os parâmetros (o padrão do AdamW no PyTorch).
3. **Épocas.** O plano dizia "até 3 épocas". Treinamos as 3 épocas completas, sem parada antecipada, para que todos os especialistas tenham o mesmo orçamento de treino e vetores de tarefa comparáveis.
4. **Conflito a partir dos pesos em fp16.** Nas rodadas completas, o conflito é calculado com os especialistas lidos dos arquivos em fp16. No piloto, ele foi calculado com os pesos em fp32. Comparamos os dois na *seed* 0: a maior diferença foi de 1,8 × 10⁻⁵ no BERTimbau, 1,1 × 10⁻⁴ no XLM-RoBERTa e 1,6 × 10⁻⁵ no mDeBERTa, contra uma variação do conflito entre as camadas de 0,155, 0,276 e 0,253. A ordem das camadas por conflito foi a mesma nas três famílias, então a escolha de `k4_maior` e `k4_menor` não muda.
5. **H1 sem subtrair `k0`.** Pelo motivo dado em Métricas, isso não muda o resultado.
6. **Troca de uma *seed* no XLM-RoBERTa.** Na primeira rodada, o especialista de filmes do XLM-RoBERTa na *seed* 1 colapsou: passou a prever a classe positiva em 98% dos textos de filmes, com Macro-F1 de 0,36 no próprio domínio (0,86 nas *seeds* 0 e 2). O treino terminou sem erro; a falha só aparece nas previsões. Como a fusão faz a média dos três especialistas, a falha contaminou todas as configurações dessa *seed*, inclusive `k0`, e já aparecia na validação: nas configurações `camadaX`, o Macro-F1 médio em filmes foi de 0,75, contra 0,80 e 0,81 nas outras *seeds*. O critério, definido depois de ver a falha, é: um especialista que prevê a mesma classe em mais de 90% dos textos do próprio domínio é um treino que falhou. Entre os 27 especialistas, só esse atendeu ao critério; nos demais, a fração de positivos ficou entre 46% e 57%. Trocamos a *seed* 1 do XLM-RoBERTa pela *seed* 3, treinando de novo os três especialistas, que precisam partir do mesmo θ₀. As outras famílias seguem com as *seeds* 0, 1 e 2. Os resultados da primeira rodada estão no Drive do grupo (`resultados/rodada_original/`). Com eles, no XLM-RoBERTa, H1 e H2 também seriam refutadas, e H3 ficaria indefinida, porque `k12` não superava `k0`.

## Referências desta seção

As demais citações desta seção (Conneau et al., 2020; Fedus, Zoph e Shazeer, 2022; He, Gao e Chen, 2023; Ilharco et al., 2023; Souza, Nogueira e Lotufo, 2020; Sukhbaatar et al., 2024; Wortsman et al., 2022) já estão na lista da Introdução.

- Berg-Kirkpatrick, T.; Burkett, D.; Klein, D. (2012). An Empirical Investigation of Statistical Significance in NLP. EMNLP-CoNLL 2012. https://aclanthology.org/D12-1091
- Dror, R.; Baumer, G.; Shlomov, S.; Reichart, R. (2018). The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing. ACL 2018. https://aclanthology.org/P18-1128
- Koehn, P. (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP 2004. https://aclanthology.org/W04-3250
