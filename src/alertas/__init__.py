"""Sinais de alerta: PD interna de uma carteira PJ contra a informação de mercado do framework, por tomador.
O alerta não muda a PD: abre revisão. Nada do que o usuário envia é gravado em disco."""
import os, sys
_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path: sys.path.insert(0, _SRC)      # edf, migracao, provisao, aplicacoes vivem em src/
