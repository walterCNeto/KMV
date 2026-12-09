"""Passo 0: zip local com mais de 1 dia é rebaixado; com menos, não (salvo mudança de tamanho/Last-Modified no servidor)."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import cvm_zip as cz

def _contexto(tmp_path, idade_s):
    dest = str(tmp_path / 'zips' / 'itr_cia_aberta_2026.zip'); os.makedirs(os.path.dirname(dest))
    open(dest, 'wb').write(b'antigo'); t = time.time() - idade_s; os.utime(dest, (t, t))
    chamadas = []
    get = lambda url: chamadas.append(url) or b'novo'
    return dest, chamadas, get

def test_zip_com_mais_de_um_dia_e_rebaixado(tmp_path):
    dest, ch, get = _contexto(tmp_path, 25 * 3600)
    p, novo = cz.obtem_zip('http://x/itr.zip', dest, get=get, head=lambda u: ('6', 'sab'))
    assert novo and len(ch) == 1 and open(p, 'rb').read() == b'novo' and time.time() - os.path.getmtime(p) < 60

def test_zip_com_menos_de_um_dia_nao_e_rebaixado(tmp_path):
    dest, ch, get = _contexto(tmp_path, 3600)
    p, novo = cz.obtem_zip('http://x/itr.zip', dest, get=get, head=lambda u: ('6', 'sab'))  # sem metadados anteriores e servidor responde: baixa uma vez
    ch.clear(); p, novo = cz.obtem_zip('http://x/itr.zip', dest, get=get, head=lambda u: ('6', 'sab'))  # mesmo tamanho/Last-Modified do último download
    assert not novo and ch == [] and open(p, 'rb').read() == b'novo'
    # servidor inacessível: mantém o local
    assert cz.obtem_zip('http://x/itr.zip', dest, get=get, head=lambda u: (None, None))[1] is False

def test_zip_recente_muda_no_servidor(tmp_path):
    dest, ch, get = _contexto(tmp_path, 3600)
    cz.obtem_zip('http://x/itr.zip', dest, get=get, head=lambda u: ('6', 'sab')); ch.clear()
    p, novo = cz.obtem_zip('http://x/itr.zip', dest, get=get, head=lambda u: ('9', 'dom'))  # tamanho/Last-Modified mudaram
    assert novo and len(ch) == 1

def test_ano_antigo_so_baixa_se_faltar(tmp_path):
    dest, ch, get = _contexto(tmp_path, 400 * 24 * 3600)
    assert cz.obtem_zip('http://x/itr.zip', dest, recente=False, get=get)[1] is False and ch == []
    os.remove(dest); assert cz.obtem_zip('http://x/itr.zip', dest, recente=False, get=get, head=lambda u: (None, None))[1] is True
