"""XLSX do resultado dos sinais de alerta, montado inteiro em memória."""
import io
import pandas as pd
from .sinais import CODIGOS, NOMES_SINAIS, SEVERIDADES

BASE_SIMULADA = 'BASE SIMULADA'

def _params_tabela(params):
    if isinstance(params, pd.DataFrame): return params
    return pd.DataFrame([(k, ','.join(v) if isinstance(v, tuple) else v) for k, v in params.items()], columns=['parametro', 'valor'])

def exporta(resultado, concordancia, resumo, params, hash_entrada, data_base='', avisos=()):
    """Bytes com as abas Resumo, Alertas, Tomadores, Concordancia e Parametros. concordancia: (contagens, % por linha). hash_entrada: SHA-256 do arquivo enviado ou 'BASE SIMULADA'."""
    A = resultado[~resultado.severidade.isin(['sem alerta', 'não avaliado'])]; C, P = concordancia
    C = C.assign(**{'sem rating de mercado': pd.Series(resumo.get('sem_rating', {}))}).fillna(0).astype(int) if 'sem_rating' in resumo else C
    L = [('Origem da base', BASE_SIMULADA + ', nenhum tomador é real' if hash_entrada == BASE_SIMULADA else 'arquivo enviado'),
         ('SHA-256 do arquivo enviado', hash_entrada), ('Data-base do mercado', data_base), ('Tomadores', len(resultado)), ('EAD total (R$)', float(resultado.ead_total.sum())), ('EAD em alerta (R$, sem os informativos)', float(A[A.severidade != 'informativo'].ead_total.sum()))]
    L += [(f'Severidade {s}', int((resultado.severidade == s).sum())) for s in SEVERIDADES]
    L += [(f'{k} {NOMES_SINAIS[k]}', int(resultado.sinais.str.split(';').map(lambda x: k in x).sum())) for k in CODIGOS]
    L += [(f'Cobertura, {r}', resumo[k]) for k, r in (('cobertura', 'fração dos tomadores com rating de mercado'), ('cobertura_ead', 'fração da EAD com rating de mercado'), ('sem_rating_mercado', 'tomadores sem rating de mercado (não avaliados nos sinais S2, S3, S4 e S6)')) if k in resumo]
    L += [(f'Concordância, {r}', resumo[k]) for k, r in (('tomadores', 'tomadores com rating de mercado (base das medidas abaixo)'), ('diagonal', 'fração na diagonal'), ('dois_ou_mais', 'fração a 2 notches ou mais'), ('assimetria', 'assimetria (mercado pior menos mercado melhor)'))]
    L += [('Nota', a) for a in avisos]
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine='xlsxwriter', engine_kwargs=dict(options=dict(in_memory=True, strings_to_formulas=False, strings_to_urls=False))) as xw:
        for nome, T in (('Resumo', pd.DataFrame(L, columns=['item', 'valor'])), ('Alertas', A), ('Tomadores', resultado)):
            T.to_excel(xw, sheet_name=nome, index=False); ws = xw.sheets[nome]; ws.freeze_panes(1, 0); ws.set_column(0, len(T.columns) - 1, 20)
        xw.sheets['Resumo'].set_column(0, 0, 45); xw.sheets['Resumo'].set_column(1, 1, 90)
        C.to_excel(xw, sheet_name='Concordancia', startrow=1); P.to_excel(xw, sheet_name='Concordancia', startrow=len(C) + 5)
        ws = xw.sheets['Concordancia']; ws.write(0, 0, 'Contagens (linhas = rating equivalente interno, colunas = rating de mercado)'); ws.write(len(C) + 4, 0, 'Fração por linha'); ws.set_column(0, len(C.columns), 14)
        _params_tabela(params).to_excel(xw, sheet_name='Parametros', index=False); xw.sheets['Parametros'].set_column(0, 2, 28)
    return bio.getvalue()
