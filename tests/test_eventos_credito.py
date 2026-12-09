"""Base de eventos de crédito (src/eventos_credito.py): normalização, regras de texto, episódios de default e ligação a conhecidos.py."""
import os, sys, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import eventos_credito as ec, conhecidos

PAD = ec.carrega_padroes()
cat = lambda t: ec.classifica_texto(ec.norm(t), PAD)

def test_normalizacao_acentos_e_codificacao_quebrada():
    assert ec.norm('Pedido de Recuperac¸a~o  Judicial') == 'pedido de recuperacao judicial'
    assert ec.norm('FALÊNCIA') == 'falencia'

def test_categorias_principais():
    assert 'pedido_rj' in cat('Pedido de Recuperação Judicial') and 'pedido_rj' in cat('Ajuizamento de pedido de RECUPERAÇÃO JUDICIAL')
    assert 'deferimento_rj' in cat('Deferimento do Processamento da Recuperação Judicial')
    assert 'plano_rj_aprovado_homologado' in cat('Homologação do Plano de Recuperação Judicial')
    assert cat('Plano de Recuperação Extrajudicial') == ['rec_extrajudicial']
    assert 'falencia' in cat('Decretação de Falência') and 'chapter_11' in cat('Pedido de Chapter 11') and 'chapter_11' in cat('Capítulo 11 nos EUA')
    assert 'vencimento_antecipado' in cat('Vencimento Antecipado de Debêntures')
    assert 'inadimplemento' in cat('Não pagamento de juros das debêntures') and 'waiver_covenant' in cat('Waiver de covenants financeiros')
    assert 'reestruturacao_divida' in cat('Reestruturação da Dívida') and 'encerramento_rj' in cat('Encerramento da Recuperação Judicial')
    assert {'pedido_rj', 'chapter_11'} <= set(cat('Pedido de Recuperação Judicial e Chapter 11'))  # mais de uma categoria no mesmo documento

def test_exclusoes_de_falso_positivo():
    assert 'inadimplemento' not in cat('Não pagamento de dividendos') and 'inadimplemento' not in cat('Fitch eleva Issuer Default Rating')
    assert 'falencia' not in cat('Desistência de Pedido de Falência') and 'pedido_rj' not in cat('Plano de Recuperação Judicial protocolado')
    assert 'rec_extrajudicial' not in cat('Pedido de Recuperação Judicial') and cat('Resultado do 3T24') == []

def test_pedido_falencia_credor_e_pre_rj():
    assert cat('Esclarecimento sobre Pedido de Falência') == ['pedido_falencia_credor']
    assert 'falencia' not in cat('Requerimento de falência') and 'falencia' in cat('Decretação de Falência da Companhia') and 'falencia' in cat('Pedido de autofalência')
    assert cat('Propositura de medida cautelar de urgência em caráter antecedente ao ajuizamento de pedido de recuperação extrajudicial') == ['pre_rj']
    assert cat('Mediação pré-insolvência') == ['pre_rj'] and cat('Medida cautelar da ANEEL') == []

def test_reestruturacao_no_exterior_sem_chapter_11():
    for t in ('Empresa obtém proteção judicial nos Estados Unidos', 'Início de processo de reorganização em Nova York', 'GOL inicia reestruturação na Justiça americana'):
        assert 'chapter_11' in cat(t), t

def test_terceiro_cita_outra_companhia_e_nao_a_propria():
    idx = {'oi': {'OI'}, 'raizen': {'RAIZ', 'RAIZE'}, 'cosan': {'COSAN'}, 'vtal': {'VTAL'}, 'v tal': {'VTAL'}}
    assert ec.eh_terceiro(ec.norm('Decisão sobre Falência Oi'), 'VTAL', idx)
    assert ec.eh_terceiro(ec.norm('Pedido de recuperação extrajudicial da Raízen'), 'COSAN', idx)
    assert not ec.eh_terceiro(ec.norm('Pedido de recuperação extrajudicial da Raízen'), 'RAIZ', idx)       # a própria
    assert not ec.eh_terceiro(ec.norm('Pedido de RJ da Companhia e da Oi'), 'COSAN', idx)                  # cita "Companhia"
    assert not ec.eh_terceiro(ec.norm('Pedido de Recuperação Judicial'), 'COSAN', idx)                     # não cita ninguém

def _ev(linhas):
    return pd.DataFrame([dict(cnpj=c, data_entrega=d, categorias=k, link=l, terceiro=t, revisao=r) for c, d, k, l, t, r in linhas])

def test_defaults_episodio_em_curso():
    E = _ev([('A', '2020-01-10', 'pedido_rj', 'a', False, ''), ('A', '2020-06-01', 'falencia', 'b', False, ''), ('A', '2021-02-01', 'inadimplemento', 'c', False, ''),
             ('A', '2022-03-01', 'waiver_covenant|inadimplemento', 'd', False, ''), ('B', '2020-05-05', 'waiver_covenant', 'e', False, '')])
    E = ec.episodios(E)
    assert E.situacao.tolist() == ['default', 'continuacao', 'continuacao', 'default', '']  # 2021-02 está a 245 d do último evento; 2022-03, a 393 d
    F = ec.defaults(E)
    assert F.data_evento.tolist() == ['2020-01-10', '2022-03-01'] and F.link.tolist() == ['a', 'd']  # B só tem waiver: não é default

def test_episodio_encerrado_por_encerramento_rj_e_atividade_rj():
    E = _ev([('A', '2020-01-01', 'pedido_rj', 'a', False, ''), ('A', '2020-03-01', 'encerramento_rj', 'b', False, ''), ('A', '2020-04-01', 'falencia', 'c', False, '')])
    assert ec.episodios(E).situacao.tolist() == ['default', 'continuacao', 'default']
    E = _ev([('A', '2020-01-01', 'pedido_rj', 'a', False, ''), ('A', '2021-06-01', 'falencia', 'b', False, '')])
    assert ec.episodios(E).situacao.tolist() == ['default', 'default']  # 517 d sem eventos
    at = pd.DataFrame(dict(cnpj=['A'], data_entrega=['2020-12-01']))   # documento de companhia em RJ no meio mantém o episódio aberto
    assert ec.episodios(E, atividade=at).situacao.tolist() == ['default', 'continuacao']

def test_terceiro_nao_conta_e_revisao_manual():
    E = _ev([('A', '2020-01-10', 'pedido_rj', 'a', True, ''), ('A', '2020-02-10', 'falencia', 'b', False, '')])
    assert ec.episodios(E).situacao.tolist() == ['', 'default']
    D = pd.DataFrame(dict(protocolo=['p1', 'p2', 'p3'], cnpj=['A', 'A', 'A'], data_entrega=['2020-01-10', '2020-02-10', '2021-01-01'], link=list('abc'), nome='A', assunto='x', categoria='c'))
    E = E.assign(protocolo=['p1', 'p2'], nome='A', assunto='x', categoria='c')
    rev = pd.DataFrame(dict(protocolo=['p1', 'p2', 'p3'], decisao=['incluir', 'excluir', 'incluir'], data=['', '', ''], tipo=['pedido_rj', '', 'chapter_11'], observacao=''))
    R = ec.episodios(ec.aplica_revisao(E, D, rev))
    assert R.protocolo.tolist() == ['p1', 'p2', 'p3'] and R.situacao.tolist() == ['default', '', 'default']  # incluir vence terceiro e entra mesmo sem categoria; excluir sai
    R = ec.aplica_revisao(E, D, pd.DataFrame(dict(protocolo=['p2'], decisao=['data_corrigida'], data=['2020-03-03'], tipo='', observacao='')))
    assert R.loc[R.protocolo == 'p2', 'data_entrega'].item() == '2020-03-03'

def test_conhecidos_default_24_meses(tmp_path):
    f = tmp_path / 'defaults.csv'
    pd.DataFrame(dict(cnpj=['1', '2'], data_evento=['2025-06-01', '2023-06-01'], tipo=['pedido_rj'] * 2, link=['x', 'y'])).to_csv(f, index=False)
    assert conhecidos.cnpjs_default_recente('2026-12-01', path=str(f)) == {'1'}  # '2' tem mais de 24 meses
    assert conhecidos.cnpjs_default_recente('2027-07-01', path=str(f)) == set()
