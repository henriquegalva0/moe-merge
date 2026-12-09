#!/usr/bin/env bash
# Roda o estudo inteiro, na ordem do README:
#
#   bash scripts/rodar_tudo.sh
#
# testes -> roteador -> 3 pilotos (seed 0) -> 3 rodadas completas -> Tabelas 1 e 2 -> figuras
#
# No fim, junta em para_o_drive/ o que vai para o Drive do grupo.
#
# A saída de cada passo vai para logs/<passo>.log. Um passo que termina bem deixa
# logs/<passo>.ok e é pulado quando o script roda de novo (por exemplo, depois de
# uma queda). Para refazer um passo, apague o .ok dele. As rodadas completas
# também não treinam de novo um especialista que já está salvo em especialistas/.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTHONUNBUFFERED=1  # mostra as mensagens na hora, e não só no fim
PY=${PYTHON:-python}

agora() { date '+%d/%m %H:%M'; }

passo() {  # passo <nome> <comando...>
    local nome=$1; shift
    if [ -f "logs/$nome.ok" ]; then
        echo "[pulado] $nome (já feito; apague logs/$nome.ok para refazer)"
        return 0
    fi
    echo
    echo "[$(agora)] começando: $nome"
    if "$@" 2>&1 | tee "logs/$nome.log"; then
        touch "logs/$nome.ok"
        echo "[$(agora)] terminou: $nome"
    else
        echo
        echo "ERRO em $nome. Veja logs/$nome.log, corrija e rode de novo:"
        echo "o que já terminou não roda outra vez."
        exit 1
    fi
}

# Conferências antes de gastar horas de GPU.
if [ ! -f data/main/concatenated.csv ]; then
    echo "Falta data/main/concatenated.csv (Kaggle ou Drive do grupo)."
    exit 1
fi
if ! $PY -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "O PyTorch não está vendo a GPU. Confira com: nvidia-smi"
    exit 1
fi
$PY - > logs/ambiente.txt <<'EOF'
import platform, torch, transformers, sklearn, pandas
print('GPU:', torch.cuda.get_device_name(0))
print('python', platform.python_version(), '| torch', torch.__version__, '| CUDA', torch.version.cuda,
      '| transformers', transformers.__version__, '| scikit-learn', sklearn.__version__, '| pandas', pandas.__version__)
EOF
cat logs/ambiente.txt
echo "Começo: $(agora)" >> logs/ambiente.txt

passo testes           $PY -m pytest -q tests
passo roteador         $PY scripts/src/router.py
# Depois de cada piloto, guarda uma cópia do conflito da seed 0 (calculado com os
# pesos em fp32): a rodada completa recalcula com os pesos salvos em fp16 e
# sobrescreve o arquivo. No fim, os dois são comparados.
piloto() {  # piloto <familia> <script>
    $PY "$2" && cp "conflito_$1.csv" "logs/conflito_$1_piloto.csv"
}
passo piloto_bert      piloto bert    scripts/train/test/t_bertimbau.py
passo piloto_roberta   piloto roberta scripts/train/test/t_xlmroberta.py
passo piloto_deberta   piloto deberta scripts/train/test/t_mdeberta.py
echo
echo "Pilotos (k12 - k0 na validação, seed 0), já dá para mandar ao grupo:"
for f in bert roberta deberta; do
    echo "  $f: $(grep -h 'k12 - k0' "logs/piloto_$f.log" | tail -1)"
done
passo completo_bert    $PY scripts/train/main/m_bertimbau.py
passo completo_roberta $PY scripts/train/main/m_xlmroberta.py
passo completo_deberta $PY scripts/train/main/m_mdeberta.py
# O tabelas.py preenche a planilha do grupo. Baixo a do Drive (resultados/), que já tem a aba
# Parâmetros do Sandro; sem internet, o tabelas.py cria uma em branco e preenche.
[ -f Tabelas_1_e_2.xlsx ] || curl -sSL --fail -o Tabelas_1_e_2.xlsx \
    "https://drive.usercontent.google.com/download?id=17OlEbkrmW-QFa8ZmFZXGp0gpBrmxr52a&export=download&confirm=t" \
    || rm -f Tabelas_1_e_2.xlsx
passo tabelas          $PY scripts/src/tabelas.py
passo figuras          $PY scripts/src/figures.py .

echo "Fim: $(agora)" >> logs/ambiente.txt

# Junta numa pasta só o que vai para o Drive do grupo, com as mesmas pastas de lá.
# Os especialistas não são copiados (cerca de 12 GB): eles já estão em especialistas/,
# no formato da pasta especialistas/ do Drive.
rm -rf para_o_drive
mkdir -p para_o_drive/resultados para_o_drive/relatorio
cp rotas.csv preds_*.csv conflito_*.csv tabelas.md Tabelas_1_e_2.xlsx figura*.png para_o_drive/resultados/
cp -r logs para_o_drive/resultados/
rm -f para_o_drive/resultados/logs/*.ok
# Saídas da primeira rodada do XLM-RoBERTa, com a seed 1 que colapsou (Métodos, desvio 6).
[ -d rodada_original ] && cp -r rodada_original para_o_drive/resultados/
cp docs/relatorio/secao_metodos.md para_o_drive/relatorio/
echo
echo "================ RESUMO ================"
for f in bert roberta deberta; do
    echo "Piloto $f: $(grep -h 'k12 - k0' "logs/piloto_$f.log" | tail -1)"
done
echo
$PY - <<'EOF2'
from pathlib import Path
import pandas as pd
for f in ['bert', 'roberta', 'deberta']:
    if not Path(f'logs/conflito_{f}_piloto.csv').exists():
        print(f'Conflito seed 0, {f}: sem a cópia do piloto para comparar')
        continue
    piloto =pd.read_csv(f'logs/conflito_{f}_piloto.csv').set_index('camada').conflito
    completo = pd.read_csv(f'conflito_{f}.csv').query('seed == 0').set_index('camada').conflito
    print(f'Conflito seed 0, {f}: maior diferença fp32 x fp16 = {(piloto - completo).abs().max():.1e}'
          f' (o conflito varia {completo.max() - completo.min():.3f} entre as camadas)')
EOF2
echo
cat tabelas.md
echo "Figuras: figura1.png e figura2.png | Roteador: logs/roteador.log | Ambiente: logs/ambiente.txt"
echo "Para o Drive: o conteúdo de para_o_drive/ vai para as pastas de mesmo nome no Drive;"
echo "os especialistas ($(du -sh especialistas | cut -f1)) vão de especialistas/ para especialistas/."
