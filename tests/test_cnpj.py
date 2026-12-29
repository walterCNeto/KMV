"""CNPJ numérico e alfanumérico (src/cnpj.py) na leitura, validação e casamento."""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import cnpj
from aplicacoes import marcacao as mc
from provisao import pd as pdm

ALFA = '12.ABC.345/01DE-35'

def test_limpa_valida_e_raiz():
    assert cnpj.limpa(ALFA) == '12ABC34501DE35' and cnpj.limpa(ALFA.lower()) == '12ABC34501DE35' and cnpj.limpa('33.042.730/0001-04') == '33042730000104'
    assert cnpj.valido('12ABC34501DE35') and cnpj.valido('33042730000104')
    assert not cnpj.valido('12ABC34501DEAB') and not cnpj.valido('1234') and not cnpj.valido(None)      # os dois verificadores são numéricos
    assert cnpj.limpa('não informado') == '' and cnpj.limpa(float('nan')) == ''
    assert cnpj.raiz(ALFA) == '12ABC345'

def test_casamento_pela_raiz():
    assert mc.raiz(ALFA) == mc.raiz('12abc345000299') == '12ABC345' and mc.raiz(None) == ''
    assert pdm.cnpj14([ALFA, None, '0', 4273000104]).tolist() == ['12ABC34501DE35', '', '', '00004273000104']

def test_busca_por_texto():
    assert cnpj.busca('12.abc.345') == '12ABC345' and cnpj.busca('Vale') == '' and cnpj.busca('grupo 3 corações') == ''
