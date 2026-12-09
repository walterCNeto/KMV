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

def test_defaults_um_por_episodio():
    E = pd.DataFrame(dict(cnpj=['A'] * 4 + ['B'], data_entrega=['2020-01-10', '2020-06-01', '2021-02-01', '2022-03-01', '2020-05-05'],
                          categorias=['pedido_rj', 'falencia', 'inadimplemento', 'waiver_covenant|inadimplemento', 'waiver_covenant'], link=list('abcde')))
    F = ec.defaults(E)
    assert F.cnpj.tolist() == ['A', 'A', 'A'] and F.data_evento.tolist() == ['2020-01-10', '2021-02-01', '2022-03-01']  # 2020-06 cai na janela de 365 d; 2021-02 está a 388 d
    assert F.tipo.tolist() == ['pedido_rj', 'inadimplemento', 'inadimplemento'] and F.link.tolist() == ['a', 'c', 'd']  # B só tem waiver: não é default

def test_conhecidos_default_24_meses(tmp_path):
    f = tmp_path / 'defaults.csv'
    pd.DataFrame(dict(cnpj=['1', '2'], data_evento=['2025-06-01', '2023-06-01'], tipo=['pedido_rj'] * 2, link=['x', 'y'])).to_csv(f, index=False)
    assert conhecidos.cnpjs_default_recente('2026-12-01', path=str(f)) == {'1'}  # '2' tem mais de 24 meses
    assert conhecidos.cnpjs_default_recente('2027-07-01', path=str(f)) == set()
