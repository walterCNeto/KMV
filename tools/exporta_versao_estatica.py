"""Gera a vers\u00e3o est\u00e1tica do aplicativo para entrega ao banco, numa pasta fora deste reposit\u00f3rio.

Uso:  python tools/exporta_versao_estatica.py DESTINO [--data AAAA-MM-DD]
"""
import argparse, datetime, json, os, re, shutil, subprocess, sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FORA = {'run_kmv.bat'}
DATA_NO_NOME = re.compile(r'(\d{4}-\d{2}-\d{2})')

def git(*a): return subprocess.run(['git', *a], cwd=BASE, capture_output=True, text=True, check=True).stdout

def troca(texto, velho, novo, arquivo):
    n = texto.count(velho)
    if n != 1: sys.exit(f'{arquivo}: trecho encontrado {n} vezes (esperado 1); exporta\u00e7\u00e3o interrompida. Trecho: {velho[:70]}')
    return texto.replace(velho, novo)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('destino'); ap.add_argument('--data')
    a = ap.parse_args(); dest = os.path.abspath(a.destino)
    if os.path.commonpath([dest, BASE]) == BASE: sys.exit('O destino precisa ficar fora deste reposit\u00f3rio.')
    if os.path.exists(dest) and os.listdir(dest): sys.exit('O destino j\u00e1 existe e n\u00e3o est\u00e1 vazio.')
    arquivos = [f for f in git('ls-files', '-z').split('\0') if f]
    datas = sorted({m.group(1) for f in arquivos if f.startswith('saida/historico/resultado_') for m in [DATA_NO_NOME.search(f)] if m})
    data = a.data or datas[-1]
    if data not in datas: sys.exit(f'Data-base {data} sem rodada em saida/historico.')
    copiados = 0
    for f in arquivos:
        if f in FORA or f.startswith('tools/'): continue
        m = DATA_NO_NOME.search(os.path.basename(f))
        if f.startswith('saida/') and m and m.group(1) > data: continue
        o, d = os.path.join(BASE, f), os.path.join(dest, f)
        if not os.path.exists(o): continue
        os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copy2(o, d); copiados += 1

    commit = git('rev-parse', '--short', 'HEAD').strip()
    pdf_data = git('log', '-1', '--format=%cs', '--', 'saida/relatorio/KMV_B3_relatorio.pdf').strip() or data
    dbr = datetime.datetime.strptime(data, '%Y-%m-%d').strftime('%d/%m/%Y')
    pdfbr = datetime.datetime.strptime(pdf_data, '%Y-%m-%d').strftime('%d/%m/%Y')

    p = os.path.join(dest, 'app.py'); t = open(p, encoding='utf-8').read()
    t = troca(t, "if os.path.isdir(os.path.join(BASE, 'raw')):  # execu\u00e7\u00e3o local", "if False:  # vers\u00e3o est\u00e1tica: o aplicativo n\u00e3o dispara rodadas", 'app.py')
    t = troca(t, """sb.caption(f"Dados atualizados pela rodada agendada local; \u00faltima rodada: {datas[-1] if datas else '\u2014'}")""",
              f"""sb.caption("Vers\u00e3o est\u00e1tica para implanta\u00e7\u00e3o no banco. Dados congelados na rodada de {dbr}; nenhuma rodada \u00e9 disparada por este aplicativo.")""", 'app.py')
    t = troca(t, "+ ' (atualizado a cada rodada)')", "+ ' (vers\u00e3o est\u00e1tica)')", 'app.py')
    t = troca(t, "c_pdf.caption('Relat\u00f3rio de ' + datetime.datetime.fromtimestamp(_mt).strftime('%d/%m/%Y') + ' (atualizado \u00e0s sextas)')",
              f"c_pdf.caption('Relat\u00f3rio de {pdfbr} (vers\u00e3o est\u00e1tica)')", 'app.py')
    open(p, 'w', encoding='utf-8', newline='').write(t)

    p = os.path.join(dest, 'tests', 'test_qualidade.py'); t = open(p, encoding='utf-8').read()
    t = troca(t, 'def test_bat_so_commita_com_codigo_zero():', "@pytest.mark.skip(reason='vers\u00e3o est\u00e1tica: sem run_kmv.bat')\ndef test_bat_so_commita_com_codigo_zero():", 'tests/test_qualidade.py')
    open(p, 'w', encoding='utf-8', newline='').write(t)

    json.dump(dict(data_base=data, commit_origem=commit, gerado_em=datetime.datetime.now().isoformat(timespec='seconds'), excluidos=sorted(FORA)),
              open(os.path.join(dest, 'versao_estatica.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    open(os.path.join(dest, 'LEIA-ME_VERSAO_ESTATICA.md'), 'w', encoding='utf-8').write(f"""# Risco de Cr\u00e9dito \u2014 Vis\u00e3o de Mercado \u00b7 vers\u00e3o est\u00e1tica

C\u00f3pia do aplicativo com os dados congelados na rodada de **{dbr}** (origem: commit `{commit}`).
N\u00e3o h\u00e1 agendamento nem bot\u00e3o que dispare rodadas. O aplicativo s\u00f3 l\u00ea `saida/historico`, `saida/recalibragem` e `saida/relatorio`.
A provis\u00e3o e os sinais de alerta continuam calculando sob demanda, em mem\u00f3ria, sobre a base congelada.

## Como tornar din\u00e2mico no banco
Pontos de entrada preservados, a serem chamados pelo orquestrador nesta ordem, seguindo s\u00f3 com c\u00f3digo 0:

1. `coleta_diaria.py` (fontes de mercado, todo dia \u00fatil ao fim do dia)
2. `run_all.py` (rodada do modelo; `--relatorio` gera o PDF semanal). C\u00f3digo 2 indica rodada degradada, que n\u00e3o deve ser publicada.
3. `run_aplicacoes.py` (calibragem do spread, marca\u00e7\u00e3o, laudo, consist\u00eancia, backtest, PLA, instrumentos)
4. `src/provisao/painel_mensal.py` (painel mensal da EDF)
5. `python src/recalibragem.py candidata --se-devida` (candidata trimestral; promo\u00e7\u00e3o sempre manual)

As fontes p\u00fablicas devem ser trocadas pelos feeds contratados do banco, e as sa\u00eddas em `saida/` pela plataforma de dados interna, conforme o documento de arquitetura-alvo. Os testes (`pytest -q`) servem de port\u00e3o da esteira.
""")
    print(f'ok: {copiados} arquivos em {dest}; data-base congelada {data}; origem {commit}')

if __name__ == '__main__': main()
