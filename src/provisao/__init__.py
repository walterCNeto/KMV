"""Provisão corporate (Res. CMN 4.966 / IFRS 9): layout da carteira, parâmetros, PD de mercado, estágios e perda esperada (ECL).
Ferramenta de apoio: não substitui o modelo do banco. Nada do que o usuário envia é gravado em disco."""
import os, sys
_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path: sys.path.insert(0, _SRC)      # edf, migracao, kmv_painel vivem em src/
