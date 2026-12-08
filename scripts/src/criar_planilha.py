"""Cria a planilha com as Tabelas 1 e 2 em branco (Etapa A, item 5 do Sandro).
Uso: python scripts/src/criar_planilha.py -> Tabelas_1_e_2.xlsx
"""
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

wb = Workbook()

def tabela(ws, titulo, cabecalho, linhas, notas):
    ws['A1'] = titulo; ws['A1'].font = Font(bold=True, size=12)
    ws['A2'] = notas; ws['A2'].font = Font(italic=True, size=9); ws['A2'].alignment = Alignment(wrap_text=True, vertical='top')
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=len(cabecalho))
    ws.row_dimensions[2].height = 48
    for j, h in enumerate(cabecalho, 1):
        c = ws.cell(row=4, column=j, value=h)
        c.font = Font(bold=True); c.fill = PatternFill('solid', fgColor='DDEBF7')
        c.alignment = Alignment(wrap_text=True, horizontal='center', vertical='center')
        c.border = Border(*[Side(style='thin')] * 4)
    ws.row_dimensions[4].height = 45
    for i, l in enumerate(linhas, 5):
        for j, v in enumerate(l, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.border = Border(*[Side(style='thin')] * 4)
            if j == 1: c.font = Font(bold=(v == 'Decisão'))
    ws.column_dimensions['A'].width = 20
    for col in 'BCDEF': ws.column_dimensions[col].width = 18

ws = wb.active; ws.title = 'Tabela 1'
tabela(ws, 'Tabela 1. Macro-F1 no teste (média ± desvio-padrão entre seeds)',
       ['Família', 'k = 0 (fundido)', 'k = 4 maior conflito', 'k = 4 menor conflito',
        'k = 4 sorteio (média)', 'k = 12 (separado)'],
       [['BERT'], ['RoBERTa'], ['DeBERTa']],
       'Formato de cada célula: 0,912 ± 0,004. Fonte: preds_<familia>.csv, script de IC (scripts/src/bootstrap.py). '
       'Média e desvio-padrão entre as seeds 0, 1 e 2; Macro-F1 por domínio antes da média entre domínios.')

ws = wb.create_sheet('Tabela 2')
tabela(ws, 'Tabela 2. Teste das hipóteses (valor e IC de 95%)',
       ['Família', 'H1: Spearman [IC]', 'H2: diferença (p.p.) [IC]', 'H3: recuperação (%) [IC]',
        'Roteador: acerto (%)', 'H1', 'H2', 'H3'],
       [['BERT'], ['RoBERTa'], ['DeBERTa'], ['Decisão', '', '', '', '—']],
       'Formato de cada célula: valor [limite inferior; limite superior]. '
       'Limiar: H1 ≥ 0,5; H2 ≥ 1 p.p.; H3 ≥ 90%. Decisão por célula: confirmada (IC inteiro acima do limiar), '
       'refutada (IC inteiro abaixo) ou inconclusiva (IC cruza o limiar). Linha Decisão: generaliza só se confirmada nas 3 famílias. '
       'H1 é sempre exploratória (12 camadas).')

ws = wb.create_sheet('Parâmetros'
)
tabela(ws, 'Tabela de parâmetros (Etapa B, item 3 do Sandro)',
       ['Família', 'Modelo base', 'Pré-treino', 'Base (parâmetros)', 'Híbrido k = 4 (parâmetros)', 'Aumento (%)'],
       [['BERT', 'BERTimbau-base', 'Português'], ['RoBERTa', 'XLM-RoBERTa-base', 'Multilíngue'],
        ['DeBERTa', 'mDeBERTa-v3-base', 'Multilíngue']],
       'Híbrido k = 4: modelo base mais 2 cópias extras das FFNs em 4 camadas (a 3ª é a do modelo base).')

wb.save('Tabelas_1_e_2.xlsx')
print('ok')
