"""Proteção contra rodada degradada (usado por run_all.py): cobertura de preços, empresas que chegam ao KMV e consenso de quantidade, comparados com a última rodada
commitada em saida/historico. Funções puras, mais o registro da falha (saida/run.log e saida/historico/ultima_falha.txt)."""
import datetime as dt, glob, os, re
import cobertura
import pandas as pd

def ultima_rodada(hist):
    """(data AAAA-MM-DD, resultado) do último saida/historico/resultado_*.csv (sem os ref_*); (None, None) se não houver."""
    fs = sorted((m.group(1), f) for f in glob.glob(os.path.join(hist, 'resultado_*.csv'))
                if (m := re.search(r'resultado_(\d{4}-\d{2}-\d{2})\.csv$', os.path.basename(f))))
    if not fs: return None, None
    return fs[-1][0], pd.read_csv(fs[-1][1], dtype={'cnpj': str})

def cobertura_precos(esperados, frescos):
    """Fração dos tickers esperados (negociados nas últimas 2 semanas segundo o histórico) com preço baixado agora; 1 se não há esperados."""
    esperados = list(esperados)
    return sum(t in frescos for t in esperados) / len(esperados) if esperados else 1.0

def razao_empresas(cnpjs_anteriores, cnpjs_com_preco):
    """Fração das empresas analisadas na última rodada que ainda têm preço; 1 se não há rodada anterior."""
    return len(set(cnpjs_anteriores) & set(cnpjs_com_preco)) / len(set(cnpjs_anteriores)) if len(set(cnpjs_anteriores)) else 1.0

def motivos_precos(cobertura, empresas, cobertura_min, empresas_min):
    m = []
    if cobertura < cobertura_min: m.append(f'cobertura de preços {cobertura:.1%} < {cobertura_min:.0%} (tickers esperados com preço no download)')
    if empresas < empresas_min: m.append(f'empresas com preço {empresas:.1%} < {empresas_min:.0%} das analisadas na última rodada')
    return m

def avalia_resultado(R, n_anterior, empresas_min, qtd_min):
    """Depois do KMV: (motivos, razão de empresas cobertas, fração das analisadas com shares_yahoo e shares_fundamentus). Cobertas: analisadas ou com EDF congelada."""
    an = R[R.status == 'analisada']; n = len(an) + int(cobertura.congeladas(R).sum())
    razao = n / n_anterior if n_anterior else 1.0
    qtd = float((an.get('shares_yahoo', pd.Series(dtype=float)).notna() & an.get('fund_nro_acoes', pd.Series(dtype=float)).notna()).mean()) if len(an) else 0.0
    m = []
    if razao < empresas_min: m.append(f'empresas analisadas ou com EDF congelada {n} = {razao:.1%} < {empresas_min:.0%} da última rodada ({n_anterior})')
    if qtd < qtd_min: m.append(f'consenso de quantidade ausente: só {qtd:.1%} das analisadas têm shares_yahoo e shares_fundamentus (mínimo {qtd_min:.0%})')
    return m, razao, qtd

def registra_falha(base, motivos, ultima_data=None, agora=None):
    """Escreve o motivo em saida/historico/ultima_falha.txt (1ª linha: data e hora; 2ª: data da última rodada) e acrescenta em saida/run.log."""
    agora = agora or dt.datetime.now().replace(microsecond=0)
    hist = os.path.join(base, 'saida', 'historico'); os.makedirs(hist, exist_ok=True)
    txt = f'{agora.isoformat()}\nultima_rodada={ultima_data or ""}\n' + '\n'.join(motivos) + '\n'
    open(os.path.join(hist, 'ultima_falha.txt'), 'w', encoding='utf-8').write(txt)
    with open(os.path.join(base, 'saida', 'run.log'), 'a', encoding='utf-8') as f:
        f.write(f'[{agora.isoformat()}] RODADA DEGRADADA, nada foi gravado em saida/historico: ' + '; '.join(motivos) + '\n')
    return txt

def le_falha(hist):
    """(datetime da falha, data da última rodada, motivos) de ultima_falha.txt; None se não existe ou ilegível."""
    f = os.path.join(hist, 'ultima_falha.txt')
    if not os.path.exists(f): return None
    try:
        L = open(f, encoding='utf-8').read().splitlines()
        return dt.datetime.fromisoformat(L[0]), L[1].split('=', 1)[1] if len(L) > 1 else '', L[2:]
    except Exception: return None
