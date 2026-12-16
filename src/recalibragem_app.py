"""Seção "Recalibragem periódica" da aba Consistência (só leitura: a promoção é manual, por src/recalibragem.py)."""
import json, os
import pandas as pd, streamlit as st
import formato as fmt
import recalibragem as rc

NOMES = {'edf': 'Calibragem DD→EDF', 'escala_rating': 'Escala de rating', 'spread_qp': 'Spread: α e β da PD implícita', 'pd': 'EDF e escala de rating', 'spread': 'Spread (α e β)'}

def _txt(v):
    """Célula de exibição: colunas misturam texto, inteiro e real."""
    if v is None or (isinstance(v, float) and pd.isna(v)): return '–'
    if isinstance(v, float): return fmt.num(v, 0 if abs(v) >= 1e4 else 4)
    return str(v)

def _tabela(linhas, colunas):
    st.dataframe(pd.DataFrame({titulo: [_txt(x.get(c)) for x in linhas] for c, titulo in colunas.items()}), hide_index=True, width='stretch')

def secao(amb):
    st.subheader('Recalibragem periódica')
    st.caption('A promoção é manual: nada aqui muda o modelo. A candidata é gerada depois de 15/01, 15/04, 15/07 e 15/10 e só passa a valer com '
               '`python src/recalibragem.py promove AAAA-MM-DD --componente {edf,escala,spread_qp} --responsavel X --justificativa "..."` (um `--componente` por item; **EDF e escala são promovidas juntas**, porque a PD por rating é calibrada sobre a EDF que gera os ratings; o spread é independente; com recomendação MANTER ou INVESTIGAR, também `--contra-recomendacao`).')
    st.markdown('**Versão vigente de cada componente**')
    V = [dict(x, componente=NOMES.get(x['componente'], x['componente'])) for x in rc.versoes_vigentes(amb)]
    _tabela(V, dict(componente='Componente', estimada_em='Estimada em', promovida_em='Promovida em', responsavel='Responsável', justificativa='Justificativa ou origem', alpha='α', beta='β'))
    C = rc.candidatas(amb)
    if not C: st.info('Ainda não há candidata de recalibragem.')
    else:
        pasta = os.path.join(amb.saida, C[-1])
        with open(os.path.join(pasta, 'relatorio.json'), encoding='utf-8') as fh: J = json.load(fh)
        L_ = rc.le_log(amb); feitos = sorted(set(L_[L_.data_candidata == C[-1]].componente))
        st.markdown(f'**Última candidata: {C[-1]}** ({"promovidos: " + ", ".join(NOMES.get(n, n) for n in feitos) if feitos else "não promovida"}); recomendação geral: **{J["recomendacao"]}**')
        for k, b in J['blocos'].items():
            st.markdown(f'**{NOMES.get(k, k)}: {b["recomendacao"]}** ({b["motivo"]})')
            _tabela(b['resumo'], dict(indicador='Indicador', vigente='Vigente', candidata='Candidata'))
            _tabela(b['criterios'], dict(criterio='Critério', valor='Valor', limiar='Limiar', resultado='Resultado'))
            for a in b['avisos']: st.caption(a)
        xlsx = os.path.join(pasta, 'relatorio.xlsx')
        if os.path.exists(xlsx):
            with open(xlsx, 'rb') as fh:
                st.download_button('Baixar relatorio.xlsx', fh.read(), file_name=f'recalibragem_{C[-1]}.xlsx', key='dl_recalibragem',
                                   mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    st.markdown('**Histórico de promoções** (src/recalibragens_log.csv)')
    L = rc.le_log(amb)
    if len(L): st.dataframe(L, hide_index=True, width='stretch')
    else: st.caption('Nenhuma promoção registrada.')
