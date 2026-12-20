"""Cobertura de quem ficou sem cotação: a última EDF válida de saida/historico/ é carregada na rodada (edf_ultima, data_edf_ultima, flag edf_congelada).
A empresa fica fora do cálculo do dia, mas continua coberta. Parâmetros em src/parametros_liquidez.csv."""
import glob, os, re
import pandas as pd
import edf
import kmv_nucleo as nuc

def congeladas(R):
    """Máscara das linhas com EDF congelada (rodadas anteriores à coluna: nenhuma)."""
    return R['edf_congelada'].eq(True) if 'edf_congelada' in R else pd.Series(False, index=R.index)

def cobertas(R):
    """CNPJs cobertos: analisados na rodada ou com EDF congelada."""
    return set(R.cnpj[(R.status == 'analisada') | congeladas(R)])

def ultimas_edf(hist, data, cnpjs, meses):
    """{cnpj: (EDF, data da rodada que a calculou)}: a rodada mais recente, até `data` e com no máximo `meses` de idade, em que a empresa foi analisada (ou já trazia a EDF congelada)."""
    datas = sorted((m.group(1) for f in glob.glob(os.path.join(hist, 'resultado_????-??-??.csv')) if (m := re.search(r'(\d{4}-\d{2}-\d{2})\.csv$', f))), reverse=True)
    limite = f'{pd.Timestamp(data) - pd.DateOffset(months=int(meses)):%Y-%m-%d}'
    falta, out, cal = set(cnpjs), {}, None
    for d in (d for d in datas if limite <= d <= data):
        if not falta: break
        H = pd.read_csv(os.path.join(hist, f'resultado_{d}.csv'), dtype={'cnpj': str})
        if 'EDF' not in H:  # rodadas anteriores à calibragem DD→EDF: mesma régua, pelo DD
            cal = cal or edf.carrega_calibragem()
            if cal is None: continue
            H = edf.aplica(H, cal)
        for x in H[H.cnpj.isin(falta)].to_dict('records'):
            if x['status'] == 'analisada' and pd.notna(x['EDF']): out[x['cnpj']] = (float(x['EDF']), d)
            elif x.get('edf_congelada') in (True, 'True') and str(x['data_edf_ultima']) >= limite: out[x['cnpj']] = (float(x['edf_ultima']), str(x['data_edf_ultima']))
        falta -= set(out)
    return out

def congela(R, hist, data, par=None):
    """R com edf_ultima, data_edf_ultima e edf_congelada preenchidas nas linhas "sem cotação" que têm EDF válida no histórico. data: data-base (AAAA-MM-DD)."""
    par = par or nuc.le_liquidez(); R = R.copy()
    sem = R.status == nuc.SEM_COTACAO
    U = ultimas_edf(hist, data, R.cnpj[sem], par['validade_edf_meses'])
    tem = sem & R.cnpj.isin(U)
    R['edf_ultima'] = R.cnpj.map({c: v[0] for c, v in U.items()}).where(tem).astype(float)
    R['data_edf_ultima'] = R.cnpj.map({c: v[1] for c, v in U.items()}).where(tem)
    R['edf_congelada'] = tem
    fl = R['flags'].fillna('')
    R.loc[tem, 'flags'] = [f'{x}; {nuc.FLAG_CONGELADA}' if x else nuc.FLAG_CONGELADA for x in fl[tem]]
    return R
