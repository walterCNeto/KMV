"""Versão da EDF da rodada. A chave `versao_edf` ("atual" | "v2" | "v2b") fica em src/edf_config.json; a variável de ambiente KMV_VERSAO_EDF tem prioridade.
atual: ponto de default PC + 0,5·PNC. v2: o mesmo sem os passivos operacionais (src/passivo_operacional.py), com a mesma σ e o mesmo mapa DD→EDF.
v2b: retira só fornecedores e adiantamentos de clientes (obrigações fiscais e trabalhistas ficam) e usa o ponto de default atual em quem tem sinal de estresse (src/estresse.py).
A rodada v2 ou v2b grava a coluna versao_edf no resultado; sem a coluna, é a atual. Históricos de EDF (painel, observações mensais, rodadas anteriores) só se comparam na mesma versão,
senão a troca de versão pareceria deterioração ou melhora: por isso cada uma tem arquivos próprios, com o sufixo da versão.
A chave `paralelo_v2b` (variável KMV_PARALELO_V2B = 0 ou 1) liga o cálculo paralelo da v2b na rodada atual (src/paralelo_v2b.py), sem mudar o resultado oficial."""
import json, os

VERSOES = ('atual', 'v2', 'v2b')
OPERACIONAIS = ('v2', 'v2b')      # precisam do passivo operacional de cada balanço
CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'edf_config.json')

def versao_edf(config=CONFIG):
    v = os.environ.get('KMV_VERSAO_EDF')
    if not v:
        v = 'atual'
        if os.path.exists(config):
            with open(config, encoding='utf-8') as h: v = json.load(h).get('versao_edf', 'atual')
    if v not in VERSOES: raise ValueError(f'versao_edf inválida: {v!r} (use {" ou ".join(VERSOES)})')
    return v

def paralelo(config=CONFIG):
    """Calcular a v2b em paralelo? Só faz sentido com a versão oficial 'atual'."""
    v = os.environ.get('KMV_PARALELO_V2B')
    if v is None and os.path.exists(config):
        with open(config, encoding='utf-8') as h: v = json.load(h).get('paralelo_v2b', False)
    return str(v).lower() in ('1', 'true') and versao_edf(config) == 'atual'

def de(R):
    """Versão de um resultado_<data>.csv já lido."""
    v = R['versao_edf'].dropna() if 'versao_edf' in R else ()
    return str(v.iloc[0]) if len(v) else 'atual'

def arquivo(nome, versao=None):
    """Nome do arquivo de histórico na versão (padrão: a da configuração): kmv_painel.parquet -> kmv_painel_v2.parquet."""
    if (versao or versao_edf()) == 'atual': return nome
    a, b = os.path.splitext(nome); return f'{a}_{versao or versao_edf()}{b}'
