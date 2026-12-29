"""Painel histórico trimestral do Merton/KMV (separado da rodada diária; NÃO faz parte do run_all.py). Sob demanda:
    python run_painel.py                 tudo: preços (cache em raw/precos_hist/), KMV por companhia (retomável) e validação
    python run_painel.py --so-precos     só baixa os preços (o primeiro download é longo; pode ser interrompido e retomado: tickers já baixados são pulados)
    python run_painel.py --atualiza      incrementa os preços já em cache antes de calcular
    python run_painel.py --nproc 4       calcula as companhias em 4 processos
    python run_painel.py --refaz         descarta os resultados por companhia (work/kmv_painel/) e recalcula
    python run_painel.py --valida        só a montagem da amostra e a validação, a partir dos resultados já calculados
Saída: saida/historico/kmv_painel.parquet, kmv_painel_validacao.txt, kmv_painel_{cobertura,auc,faixas,trajetoria}.csv e a calibragem DD→EDF (src/edf_calibragem.json, saida/historico/edf_calibragem_*)."""
import argparse, datetime as dt, glob, os, re, shutil, sys
BASE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(BASE, 'src'))
import pandas as pd
import edf, kmv_painel as kp, kmv_painel_valida as kv, matrizes, versao_edf

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--so-precos', action='store_true'); ap.add_argument('--atualiza', action='store_true'); ap.add_argument('--refaz', action='store_true')
    ap.add_argument('--valida', action='store_true'); ap.add_argument('--nproc', type=int, default=1); ap.add_argument('--data-base', default=None, help='data-base dos eventos (padrão: a última rodada diária)')
    a = ap.parse_args()
    hist = os.path.join(BASE, 'saida', 'historico'); destino = os.path.join(BASE, 'work', 'kmv_painel'); pasta = os.path.join(BASE, 'raw', 'precos_hist')
    ult = sorted(glob.glob(os.path.join(hist, 'resultado_????-??-??.csv')))[-1]
    data_base = a.data_base or re.search(r'(\d{4}-\d{2}-\d{2})', ult).group(1)
    datas = kp.datas_trimestrais(); versao = versao_edf.versao_edf()
    if versao != 'atual': destino += '_' + versao
    if not a.valida:
        if a.refaz: shutil.rmtree(destino, ignore_errors=True)
        tickers = kp.carrega_universo(BASE)
        fim = (pd.Timestamp(kp.ULTIMO_T) + pd.Timedelta(days=5)).strftime('%Y-%m-%d')
        kp.baixa_indice(pasta, fim) if (a.atualiza or not os.path.exists(os.path.join(pasta, '_BVSP.parquet'))) else None
        kp.baixa_precos_hist(tickers, pasta, fim, atualiza=a.atualiza)
        if a.so_precos: return
        P0 = kp.roda_painel(BASE, datas, destino, nproc=a.nproc)
    else:
        P0 = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(destino, '*.parquet'))], ignore_index=True)
    D = matrizes.defaults_eventos(os.path.join(hist, 'eventos_credito.csv')); EP = kp.episodios_abertos(os.path.join(hist, 'eventos_credito.csv'))
    P, n_ep = kp.monta_amostra(P0, D, EP, data_base)
    P.to_parquet(os.path.join(hist, versao_edf.arquivo('kmv_painel.parquet')), index=False)
    if versao != 'atual': print(f'EDF {versao}: só o painel; validação e calibragem DD→EDF ficam as da versão atual (o mapa é o mesmo)'); return
    print(kv.relatorio(BASE, P, data_base, n_ep))
    J, T = edf.calibra(P, pd.read_parquet(os.path.join(hist, 'escores_painel.parquet'))); print('\n' + edf.grava(BASE, J, T))   # calibragem DD→EDF (src/edf.py): src/edf_calibragem.json e saida/historico/edf_calibragem_*

if __name__ == '__main__': main()
