"""Coleta diária só das fontes, sem rodar o KMV nem as aplicações: ANBIMA (debêntures, CRI/CRA, ETTJ), negócios da B3 (DEB, CRI, CRA) e SND (cadastro e eventos).
Acrescenta ao histórico em saida/historico/ (as fontes públicas guardam poucos dias). Uso: python coleta_diaria.py [AAAA-MM-DD]   (padrão: hoje).
Agendamento (Windows): ver o README. Código de saída: 0 se todas as fontes responderam; 1 se alguma falhou (as demais ficam gravadas); o log vai para saida/coleta_diaria.log."""
import datetime as dt, os, sys, traceback
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
try: sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception: pass
BASE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(BASE, 'src'))
import pandas as pd
import fontes
from aplicacoes import cri_cra, historico, negocios, snd_historico

def main(hoje=None):
    hoje = pd.Timestamp(hoje or dt.date.today()).normalize(); falhas = []
    if hoje.dayofweek >= 5: print(f'{hoje:%Y-%m-%d} é fim de semana: nada a coletar'); return 0
    passos = (('ANBIMA debêntures e ETTJ', lambda: historico.atualiza(BASE, hoje)),
              ('ANBIMA CRI/CRA', lambda: cri_cra.atualiza(BASE, esperas=fontes.ESPERAS)),
              ('B3 negócios (DEB, CRI, CRA)', lambda: negocios.atualiza(BASE, hoje + pd.Timedelta(days=1))),      # inclui o próprio dia, já encerrado às 20 h
              ('SND (cadastro e eventos)', lambda: snd_historico.atualiza(BASE, hoje)))
    for nome, f in passos:
        try: f(); print(f'ok: {nome}')
        except Exception as e: falhas.append(nome); print(f'FALHOU: {nome}: {e!r:.200}'); traceback.print_exc()
    hist = os.path.join(BASE, 'saida', 'historico')
    for arq in (historico.ARQ_DEB, historico.ARQ_ETTJ, cri_cra.HISTORICO, negocios.ARQUIVO, snd_historico.ARQ_EVENTOS):
        f = os.path.join(hist, arq)
        if not os.path.exists(f): print(f'  {arq}: ausente'); continue
        c = 'data_coleta' if arq == snd_historico.ARQ_EVENTOS else 'data'; print(f'  {arq}: até {pd.read_parquet(f, columns=[c])[c].max()}')
    print('RESUMO:', 'todas as fontes coletadas' if not falhas else 'falhas em ' + '; '.join(falhas))
    return 1 if falhas else 0

if __name__ == '__main__':
    log = os.path.join(BASE, 'saida', 'coleta_diaria.log'); os.makedirs(os.path.dirname(log), exist_ok=True)
    class Tee:
        def __init__(s, *f): s.f = f
        def write(s, x): [h.write(x) for h in s.f]
        def flush(s): [h.flush() for h in s.f]
    with open(log, 'a', encoding='utf-8') as h:
        h.write(f'\n=== {dt.datetime.now():%Y-%m-%d %H:%M} ===\n'); sys.stdout = Tee(sys.__stdout__, h)
        code = main(sys.argv[1] if len(sys.argv) > 1 else None)
        sys.stdout = sys.__stdout__
    sys.exit(code)
