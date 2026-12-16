"""Quadro "Aderência ao Manual de MVJ" (aba Consistência de preços): status e evidência de cada item, lidos dos arquivos da rodada em saida/historico/. Não calcula preço."""
import json, os
import pandas as pd
from aplicacoes import laudo_diario, marcacao as mc

COLUNAS = ['item', 'status', 'evidencia']

def _csv(hist, nome, data):
    f = os.path.join(hist, f'{nome}_{data}.csv')
    return pd.read_csv(f) if os.path.exists(f) else None

def quadro(hist, data):
    """Uma linha por item: status 'atende', 'parcial' ou 'não atende' e a evidência com os números da rodada `data`."""
    M = _csv(hist, 'marcacao', data); S = _csv(hist, 'consistencia_semaforo', data)
    f = os.path.join(hist, f'marcacao_parametros_{data}.json'); par = json.load(open(f, encoding='utf-8')) if os.path.exists(f) else {}
    sem = 'sem marcação da rodada'
    sim = lambda c: M[c].eq(True).sum() if M is not None and c in M else None
    L = []
    def linha(item, status, evidencia): L.append(dict(item=item, status=status, evidencia=evidencia))

    F = S[S.meta.str.startswith(('títulos', 'debêntures'))] if S is not None else None
    if F is None or not len(F): linha('Fórmulas de PU', 'não atende', 'sem conferência de preços na data')
    else:
        ruins = F[F.semaforo != 'verde']
        linha('Fórmulas de PU', 'atende' if not len(ruins) else 'parcial', f'PU reproduzido contra a ANBIMA: {len(F) - len(ruins)} de {len(F)} metas em verde'
              + (f'; fora da meta: {"; ".join(ruins.meta)}' if len(ruins) else '') + f' (consistencia_semaforo_{data}.csv)')
    linha('Interpolação', 'atende', 'curvas livres de risco em flat-forward, base 252 (juros.flat_forward); spread do mesmo emissor interpolado linearmente na duration, constante fora do intervalo')
    if M is None:
        for i in ('Fontes primária e secundária', 'Callable', 'Default', 'Governança'): linha(i, 'não atende', sem)
        return pd.DataFrame(L, columns=COLUNAS)
    g = M.degrau.astype(str).value_counts(); n = lambda *k: int(sum(g.get(x, 0) for x in k))
    ordem = par.get('ordem_fontes')
    linha('Fontes primária e secundária', 'atende' if ordem else 'parcial', (f'ordem_fontes_primarias = {ordem}; ' if ordem else 'rodada sem registro da ordem das fontes; ')
          + f'primárias: {n("1", "2", "2b")} papéis (negócios B3 {n("1", "2b")}, indicativa ANBIMA {n("2")}); secundárias: {n("3", "4", "5", "6", "6g")} (emissor, comparáveis, modelo, curva)')
    t = sim('teto_resgate')
    if t is None: linha('Callable', 'não atende', 'rodada anterior à regra do teto de resgate')
    else:
        sp = sim('callable_sem_preco') or 0
        linha('Callable', 'parcial', f'{int(t)} papéis com PU limitado ao PU de recompra conhecido (resgates_manual.csv ou prêmio do SND); {int(sp)} com resgate antecipado facultativo sem preço de recompra, só sinalizados. Parcial até o preço de recompra das escrituras ser cadastrado')
    im = sim('iminencia_default'); trat = par.get('tratamento_default')
    if im is None or not trat: linha('Default', 'não atende', 'rodada anterior ao parâmetro tratamento_default')
    else:
        linha('Default', 'atende' if trat == 'manual_mvj' else 'parcial', f'tratamento_default = {trat}' + ('' if trat == 'manual_mvj' else ' (valor justo do CPC 46; o deságio de 100% do manual está disponível em manual_mvj)')
              + f'; {n("D")} papéis no critério D; {int(im)} com iminencia_default para revisão')
    laudo = os.path.join(hist, laudo_diario.PASTA, f'laudo_{data}.xlsx'); o = sim('override')
    ok = os.path.exists(laudo) and o is not None and bool(par)
    linha('Governança', 'atende' if ok else 'não atende', f'laudo diário saida/historico/{laudo_diario.PASTA}/laudo_{data}.xlsx; {int(o)} override(s) com responsável, data e justificativa; parâmetros da rodada em marcacao_parametros_{data}.json'
          if ok else 'rodada sem laudo diário ou sem registro dos parâmetros')
    return pd.DataFrame(L, columns=COLUNAS)
