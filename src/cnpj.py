"""CNPJ nos dois formatos da Receita Federal: o numérico (14 dígitos) e o alfanumérico (vigente desde julho de 2026: 12 posições A-Z0-9 e 2 dígitos verificadores).
Leitura, validação e casamento passam por aqui; a raiz são as 8 primeiras posições nos dois formatos."""
import re

FORMATO = re.compile(r'[A-Z0-9]{12}\d{2}')

def limpa(c):
    """Sem pontuação nem espaços, em maiúsculas. '' se vazio ou se não houver nenhum dígito (texto como 'não informado' ou 'nan')."""
    x = re.sub(r'[^A-Z0-9]', '', str(c).upper())
    return x if re.search(r'\d', x) else ''

def limpa_serie(s): return s.fillna('').astype(str).map(limpa)

def valido(c):
    """14 posições no formato (já limpo)."""
    return isinstance(c, str) and bool(FORMATO.fullmatch(c))

def raiz(c): return limpa(c)[:8]

def busca(texto):
    """Trecho de CNPJ digitado numa caixa de busca (pontuado ou não), ou '' se o texto não parece CNPJ: precisa ter dígito e só letras, dígitos e a pontuação do CNPJ, sem espaço."""
    t = str(texto).strip()
    return limpa(t) if re.fullmatch(r'[A-Za-z0-9./-]+', t) else ''
