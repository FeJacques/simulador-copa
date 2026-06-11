"""
Interface conversacional em português para o Simulador Copa 2026.
Execute:  menu.bat   (ou python -X utf8 src/menu.py)
"""
import os
import sys
import io
import re
import csv
import json
import shutil
from datetime import datetime
from typing import Optional, List, Tuple, Dict

# ── Encoding Windows ──────────────────────────────────────────────
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import (
    load_matches, load_wc2026_schedule, detect_groups,
    normalize_team, _load_former_names, _load_wc2026_extra,
    _NAME_MAP, BASE_DIR,
)
from dixon_coles import DixonColesModel
from simulator import (
    format_prediction, format_current_standings,
    format_group_simulation, simulate_groups,
)
from odds import (
    load_odds, save_odds_entry, find_match_odds,
    implied_probs, BLEND_ALPHA,
)

MODEL_PATH  = os.path.join(BASE_DIR, "cache", "model.json")
WC2026_FILE = os.path.join(BASE_DIR, "wc2026_stats.json")
RESULTS_CSV = os.path.join(BASE_DIR, "results.csv")

SEP  = "─" * 54
SEP2 = "=" * 54


# ══════════════════════════════════════════════════════════════════
#  Utilitários de terminal
# ══════════════════════════════════════════════════════════════════

def _cls():
    os.system("cls" if os.name == "nt" else "clear")


def _pause(msg: str = "  [Enter para continuar]"):
    input(f"\n{msg}")


def _ask(prompt: str) -> str:
    try:
        return input(f"\n{prompt}").strip()
    except (KeyboardInterrupt, EOFError):
        return "sair"


def _yn(prompt: str) -> bool:
    r = _ask(f"{prompt} (s/n) → ").lower()
    return r in ("s", "sim", "y", "yes", "1")


# ══════════════════════════════════════════════════════════════════
#  Parsing de linguagem natural
# ══════════════════════════════════════════════════════════════════

# Mapa português → inglês (completo, incluindo _NAME_MAP)
_PT_TO_EN: Dict[str, str] = {}
for _pt, _en in _NAME_MAP.items():
    _PT_TO_EN[_pt.lower()] = _en

# Palavras funcionais a ignorar ao extrair nomes de times
_STOP_WORDS = {
    "contra", "versus", "vs", "e", "o", "a", "de", "da", "do",
    "no", "na", "quero", "ver", "prever", "jogo", "partida", "entre",
    "time", "selecao", "seleção", "previsão", "previsao",
    "resultado", "inserir", "registrar", "placar", "como", "vai",
    "ser", "qual", "que", "um", "uma", "os", "as", "pelo", "pela",
}


def _build_search_list(wc_teams: List[str]) -> List[Tuple[str, str]]:
    """Constrói lista de (alias_lower, nome_canônico) para busca."""
    entries = []
    for team in wc_teams:
        entries.append((team.lower(), team))
        # Adicionar variantes portuguesas se houver
        for pt_lower, en in _PT_TO_EN.items():
            if en == team:
                entries.append((pt_lower, team))
    # Ordenar do mais longo para o mais curto (evita casamentos parciais)
    entries.sort(key=lambda x: -len(x[0]))
    return entries


def _find_team(query: str, search_list: List[Tuple[str, str]]) -> Optional[str]:
    """Retorna o nome canônico da seleção que melhor casa com query."""
    q = query.strip().lower()
    if not q or q in _STOP_WORDS:
        return None

    # Casamento exato
    for alias, team in search_list:
        if q == alias:
            return team

    # Query é substring do alias ou vice-versa
    matches = []
    for alias, team in search_list:
        if q in alias or alias in q:
            matches.append((team, len(alias)))
    if matches:
        matches.sort(key=lambda x: -x[1])
        return matches[0][0]

    # Sobreposição de palavras
    q_words = set(q.split()) - _STOP_WORDS
    scored = []
    for alias, team in search_list:
        a_words = set(alias.split())
        overlap = len(q_words & a_words)
        if overlap > 0:
            scored.append((team, overlap))
    if scored:
        scored.sort(key=lambda x: -x[1])
        return scored[0][0]

    return None


def _extract_two_teams(text: str, search_list: List[Tuple[str, str]]) -> List[str]:
    """
    Tenta extrair até 2 nomes de seleções de um texto livre.
    Respeita a ordem: "Brasil contra Marrocos" → [Brazil, Morocco].
    """
    # Tentar separar por conector (contra, vs, x, versus)
    parts = re.split(r"\bcontra\b|\bvs\.?\b|\bversus\b|\bentre\b|\b[xX]\b",
                     text, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 2:
        t1 = _find_team(parts[0].strip(), search_list)
        t2 = _find_team(parts[1].strip(), search_list)
        ordered = []
        if t1: ordered.append(t1)
        if t2 and t2 not in ordered: ordered.append(t2)
        if ordered:
            return ordered

    # Fallback: extrair por ordem de aparecimento no texto (mais longo primeiro)
    found  = []
    text_l = text.lower()
    for alias, team in search_list:
        if alias in text_l and team not in found:
            found.append(team)
            text_l = text_l.replace(alias, " ", 1)
            if len(found) == 2:
                break
    return found


def _parse_score(text: str) -> Optional[Tuple[int, int]]:
    """Extrai placar de textos como '2-1', '2x1', '2 a 1', '2 por 1'."""
    patterns = [
        r"(\d+)\s*[x\-]\s*(\d+)",
        r"(\d+)\s+a\s+(\d+)",
        r"(\d+)\s+por\s+(\d+)",
        r"(\d+)\s+(?:a\s+)?(\d+)",
    ]
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return int(m.group(1)), int(m.group(2))
    return None


def _parse_intent(text: str) -> str:
    """Classifica a intenção do usuário."""
    t = text.strip().lower()

    if t in ("q", "sair", "fechar", "tchau", "bye", "exit", "não", "nao"):
        return "sair"
    if t in ("1",) or any(kw in t for kw in [
            "prever", "previsão", "previsao", "ver jogo", "ver o jogo",
            "probabilidade", "quem ganha", "quem vai ganhar",
            "previsoes", "previsões", "chance do jogo", "analisar",
            "ver partida", "previsao do jogo"]):
        return "prever"
    if t in ("2",) or any(kw in t for kw in [
            "inserir", "registrar", "resultado", "placar", "aconteceu",
            "terminou", "acabou", "ganhou", "perdeu", "empatou", "entrar"]):
        return "inserir"
    if t in ("3",) or any(kw in t for kw in [
            "grupo", "grupos", "classificação", "classificacao",
            "tabela", "pontuação", "pontuacao", "rodada"]):
        return "grupos"
    if t in ("4",) or any(kw in t for kw in [
            "simular", "simulação", "simulacao", "cenario", "cenário",
            "chance", "projeção", "projecao", "avançar", "passar de fase"]):
        return "simular"
    if t in ("5",) or any(kw in t for kw in [
            "ranking", "melhor", "mais forte", "força", "forca",
            "rating", "classificação geral"]):
        return "ranking"
    if t in ("6", "calibrar", "recalibrar"):
        return "calibrar"
    if t in ("7",) or any(kw in t for kw in [
            "odds", "aposta", "apostas", "mercado", "bet", "bet365",
            "betano", "odd", "cotação", "cotacao", "bookmaker"]):
        return "odds"

    return "desconhecido"


# ══════════════════════════════════════════════════════════════════
#  Persistência (reutilizado de cli.py)
# ══════════════════════════════════════════════════════════════════

def _save_wc2026_stats(entry: dict):
    data = {"matches": []}
    if os.path.exists(WC2026_FILE):
        with open(WC2026_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    key = (entry["date"], entry["home_team"], entry["away_team"])
    data["matches"] = [
        m for m in data["matches"]
        if (m["date"], m["home_team"], m["away_team"]) != key
    ]
    data["matches"].append(entry)
    with open(WC2026_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _update_results_csv(date: str, home_team: str, away_team: str,
                         hs: int, as_: int) -> bool:
    updated = False
    tmp = RESULTS_CSV + ".tmp"
    with open(RESULTS_CSV, "r", encoding="utf-8", newline="") as inf, \
         open(tmp, "w", encoding="utf-8", newline="") as outf:
        reader = csv.DictReader(inf)
        writer = csv.DictWriter(outf, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if (row["date"] == date and
                    row["home_team"] == home_team and
                    row["away_team"] == away_team):
                row["home_score"] = str(hs)
                row["away_score"] = str(as_)
                updated = True
            writer.writerow(row)
    if updated:
        shutil.move(tmp, RESULTS_CSV)
    else:
        os.remove(tmp)
    return updated


def _do_calibrate(verbose: bool = True) -> DixonColesModel:
    if verbose:
        print(f"\n  Recalibrando modelo com os novos dados...", end="", flush=True)
    matches = load_matches()
    model = DixonColesModel()
    model.fit(matches, verbose=False)
    model.save(MODEL_PATH)
    if verbose:
        print(f" pronto!  ({model.n_matches} partidas, "
              f"μ={model.mu:.3f})")
    return model


# ══════════════════════════════════════════════════════════════════
#  Classe principal
# ══════════════════════════════════════════════════════════════════

class SimuladorConversacional:
    def __init__(self):
        self.model: Optional[DixonColesModel] = None
        self.schedule: List[Dict] = []
        self.groups:   Dict[str, List[str]] = {}
        self.wc_teams: List[str] = []
        self._search:  List[Tuple[str, str]] = []

    # ── Inicialização ──────────────────────────────────────────────

    def _load(self):
        if os.path.exists(MODEL_PATH):
            self.model = DixonColesModel.load(MODEL_PATH)
        else:
            print("\n  Primeira execução: calibrando modelo (~30 seg)...")
            self.model = _do_calibrate(verbose=True)

        self.schedule = load_wc2026_schedule()
        self.groups   = detect_groups(self.schedule)
        self.wc_teams = sorted(
            {m["home_team"] for m in self.schedule} |
            {m["away_team"] for m in self.schedule}
        )
        self._search = _build_search_list(self.wc_teams)

    def _reload(self):
        """Recarrega modelo e agenda após inserção."""
        self.model    = DixonColesModel.load(MODEL_PATH)
        self.schedule = load_wc2026_schedule()
        self.groups   = detect_groups(self.schedule)

    # ── Header e menus ─────────────────────────────────────────────

    def _header(self):
        n_jogados = sum(1 for m in self.schedule if m["played"])
        cal_info  = ""
        if os.path.exists(MODEL_PATH):
            mtime = os.path.getmtime(MODEL_PATH)
            cal_dt = datetime.fromtimestamp(mtime)
            cal_info = cal_dt.strftime("%d/%m %H:%M")

        print(SEP2)
        print("  SIMULADOR COPA DO MUNDO FIFA 2026")
        print("  Modelo Dixon-Coles | StatsBomb xG")
        print(SEP2)
        if self.model and self.model.fitted:
            print(f"  Modelo: {self.model.n_matches} partidas treinadas"
                  + (f"  |  Calibrado: {cal_info}" if cal_info else ""))
        print(f"  Copa 2026: {n_jogados}/72 jogos com resultado inserido")
        print(SEP)

    def _menu_principal(self):
        _cls()
        self._header()
        print("""
  O que você quer fazer?

  [1] Ver previsão de um jogo
  [2] Inserir resultado de um jogo da Copa 2026
  [3] Ver classificação dos grupos
  [4] Simular fase de grupos (50.000 cenários)
  [5] Ver ranking de força das 48 seleções
  [6] Recalibrar modelo
  [7] Atualizar odds de mercado (Bet365/Betano)
  [Q] Sair
""")
        resp = _ask("  Digite o número ou descreva em português → ")
        intent = _parse_intent(resp)

        if intent == "sair":
            raise SystemExit
        elif intent == "prever":
            self._flow_prever(resp)
        elif intent == "inserir":
            self._flow_inserir(resp)
        elif intent == "grupos":
            self._flow_grupos()
        elif intent == "simular":
            self._flow_simular()
        elif intent == "ranking":
            self._flow_ranking()
        elif intent == "calibrar":
            self.model = _do_calibrate(verbose=True)
            self._reload()
            _pause()
        elif intent == "odds":
            self._flow_odds(resp)
        else:
            # Tentar inferir times no texto → prever
            teams = _extract_two_teams(resp, self._search)
            if teams:
                self._flow_prever(resp)
            else:
                print("\n  Não entendi. Tente digitar 1, 2, 3, 4, 5 ou descreva o que quer.")
                _pause("  [Enter para voltar]")

    # ── Fluxo: PREVER ──────────────────────────────────────────────

    def _flow_prever(self, initial_input: str = ""):
        while True:
            _cls()
            self._header()
            print("  PREVISÃO DE PARTIDA\n")

            # Tentar extrair times do input inicial
            teams = _extract_two_teams(initial_input, self._search)
            initial_input = ""  # usar só na primeira iteração

            # Solicitar times que faltam
            home, away = None, None
            if len(teams) >= 2:
                home, away = teams[0], teams[1]
            elif len(teams) == 1:
                home = teams[0]

            if home is None:
                inp = _ask("  Qual seleção quer analisar? (ex: Brasil, Argentina, França) → ")
                if _parse_intent(inp) == "sair":
                    return
                home = _find_team(inp, self._search)
                if home is None:
                    home = self._pedir_time("  Seleção não reconhecida. Digite o nome novamente → ")
                    if home is None:
                        return

            if away is None:
                inp = _ask(f"  Contra qual seleção? (oponente de {home}) → ")
                if _parse_intent(inp) == "sair":
                    return
                away = _find_team(inp, self._search)
                if away is None:
                    away = self._pedir_time("  Seleção não reconhecida. Digite o nome novamente → ")
                    if away is None:
                        return

            # Calcular previsão
            print(f"\n  Calculando {home} vs {away}...\n")
            try:
                pred = self.model.predict(home, away, neutral=True)
            except ValueError as e:
                print(f"\n  Erro: {e}")
                _pause()
                return

            # xG histórico do StatsBomb
            try:
                from data_loader import build_xg_cache
                xg_cache = build_xg_cache()
                h_xgs = [v["home_xg"] for v in xg_cache.values()
                         if v["home_team"] == home and v["home_xg"] is not None]
                a_xgs = [v["away_xg"] for v in xg_cache.values()
                         if v["away_team"] == away and v["away_xg"] is not None]
                xg_h = sum(h_xgs) / len(h_xgs) if h_xgs else None
                xg_a = sum(a_xgs) / len(a_xgs) if a_xgs else None
            except Exception:
                xg_h = xg_a = None

            odds_entry = find_match_odds(home, away)
            print(format_prediction(pred, xg_h, xg_a, odds_entry=odds_entry))

            # Parâmetros do modelo
            print(f"\n  PARÂMETROS  (ATK = ataque | DEF = defesa | maior = melhor)")
            print(f"  {home:<26}  ATK {self.model.attack[home]:>+.3f}  "
                  f"DEF {self.model.defense[home]:>+.3f}")
            print(f"  {away:<26}  ATK {self.model.attack[away]:>+.3f}  "
                  f"DEF {self.model.defense[away]:>+.3f}")
            print(f"  {SEP}")

            # Continuar?
            again = _ask("  Ver outra previsão? (s/n) → ").lower()
            if again not in ("s", "sim", "y", "yes", "1"):
                return

    def _pedir_time(self, prompt: str) -> Optional[str]:
        """Pede um nome de seleção com sugestões em caso de dúvida."""
        for _ in range(3):
            inp = _ask(prompt)
            if _parse_intent(inp) == "sair":
                return None
            team = _find_team(inp, self._search)
            if team:
                return team
            # Mostrar sugestões
            sugestoes = [t for t in self.wc_teams
                         if inp.lower() in t.lower() or t.lower() in inp.lower()][:5]
            if sugestoes:
                print(f"  Sugestões: {', '.join(sugestoes)}")
            else:
                print(f"  Nenhuma seleção encontrada para '{inp}'.")
                print(f"  Exemplos: Brasil, Argentina, França, Alemanha, Portugal")
        return None

    # ── Fluxo: INSERIR RESULTADO ───────────────────────────────────

    def _flow_inserir(self, initial_input: str = ""):
        _cls()
        self._header()
        print("  INSERIR RESULTADO DA COPA 2026\n")

        # Jogos por data (mais recentes primeiro)
        hoje     = datetime.now().strftime("%Y-%m-%d")
        jogos_nao_inseridos = [
            m for m in self.schedule
            if not m["played"] and m["date"] <= hoje
        ]
        jogos_ja_inseridos   = [m for m in self.schedule if m["played"]]

        if not jogos_nao_inseridos:
            print("  Nenhum jogo pendente de inserção encontrado.")
            print("  (Todos os jogos realizados até hoje já foram registrados)\n")
            # Oferecer corrigir um resultado já inserido
            if jogos_ja_inseridos and _yn("  Quer corrigir algum resultado já inserido?"):
                jogo = self._escolher_jogo(jogos_ja_inseridos, "  Qual jogo quer corrigir?")
                if jogo:
                    self._inserir_resultado_jogo(jogo)
            return

        print(f"  {len(jogos_nao_inseridos)} jogo(s) aguardando resultado:\n")

        # Mostrar lista de jogos por data
        datas = sorted({m["date"] for m in jogos_nao_inseridos})
        opcoes = []
        for data in datas:
            dt = datetime.strptime(data, "%Y-%m-%d")
            label = dt.strftime("%d/%m/%Y")
            if data == hoje:
                label += "  (hoje)"
            print(f"  {label}")
            for m in jogos_nao_inseridos:
                if m["date"] == data:
                    opcoes.append(m)
                    idx = len(opcoes)
                    city = f" — {m['city']}" if m.get("city") else ""
                    print(f"    [{idx:>2}] {m['home_team']} vs {m['away_team']}{city}")
            print()

        # Escolha do usuário
        resp = _ask("  Qual jogo quer registrar? (número ou nome das seleções) → ")
        if _parse_intent(resp) == "sair":
            return

        jogo = None
        # Tenta por número
        if resp.strip().isdigit():
            idx = int(resp.strip()) - 1
            if 0 <= idx < len(opcoes):
                jogo = opcoes[idx]

        # Tenta por nome de time
        if jogo is None:
            teams = _extract_two_teams(resp, self._search)
            if teams:
                for m in opcoes:
                    if m["home_team"] in teams or m["away_team"] in teams:
                        jogo = m
                        break

        if jogo is None:
            print("\n  Jogo não identificado.")
            _pause()
            return

        self._inserir_resultado_jogo(jogo)

    def _inserir_resultado_jogo(self, jogo: Dict):
        """Solicita placar e estatísticas para um jogo específico."""
        home = jogo["home_team"]
        away = jogo["away_team"]
        date = jogo["date"]
        dt   = datetime.strptime(date, "%Y-%m-%d").strftime("%d/%m/%Y")

        print(f"\n  {SEP}")
        print(f"  {dt}  {home} vs {away}")
        print(f"  {SEP}\n")

        # Placar
        hs = as_ = None
        for tentativa in range(4):
            if tentativa == 0:
                resp = _ask(f"  Qual foi o placar?  (ex: 2-1  ou  2 a 1  ou  0-0) → ")
            else:
                resp = _ask("  Formato: 2-1  ou  2 a 1  → ")
            if _parse_intent(resp) == "sair":
                return
            result = _parse_score(resp)
            if result:
                hs, as_ = result
                break
            print("  Não entendi o placar. Tente novamente.")

        if hs is None:
            print("  Não foi possível registrar o placar.")
            _pause()
            return

        # Confirmar antes de prosseguir
        print(f"\n  Resultado: {home} {hs} x {as_} {away}")
        if not _yn("  Confirmar?"):
            print("  Cancelado.")
            _pause()
            return

        # Dados estatísticos opcionais
        entry = {
            "date": date, "home_team": home, "away_team": away,
            "home_score": hs, "away_score": as_,
        }

        print(f"\n  {SEP}")
        print("  DADOS ESTATÍSTICOS (opcional, melhora a precisão)")
        print(f"  {SEP}")

        if _yn("  Tem dados de xG (Expected Goals)?"):
            xg_h = self._pedir_numero(
                f"  xG de {home} (ex: 1.8): ", 0.0, 10.0)
            xg_a = self._pedir_numero(
                f"  xG de {away} (ex: 0.9): ", 0.0, 10.0)
            if xg_h is not None: entry["home_xg"] = xg_h
            if xg_a is not None: entry["away_xg"] = xg_a

        if _yn("  Tem número de chutes (finalizações)?"):
            sh = self._pedir_inteiro(f"  Chutes de {home}: ", 0, 40)
            sa = self._pedir_inteiro(f"  Chutes de {away}: ", 0, 40)
            if sh is not None: entry["home_shots"] = sh
            if sa is not None: entry["away_shots"] = sa

        if _yn("  Tem posse de bola?"):
            pb = self._pedir_numero(
                f"  Posse de {home} em % (ex: 58): ", 1.0, 99.0)
            if pb is not None: entry["home_possession"] = pb

        # Salvar
        print(f"\n  Salvando resultado...", end="", flush=True)
        _save_wc2026_stats(entry)

        # Atualizar results.csv  (tentar com nome original e normalizado)
        updated = _update_results_csv(date, home, away, hs, as_)
        if not updated:
            # Tentar com nomes originais do CSV
            for m in self.schedule:
                if m["date"] == date and m["home_team"] == home:
                    # buscar nome original no CSV
                    break
            updated = _update_results_csv(date, home, away, hs, as_)

        print(" OK")

        # Recalibrar
        self.model = _do_calibrate(verbose=True)
        self._reload()

        print(f"\n  Resultado registrado com sucesso!")
        print(f"  {home} {hs} x {as_} {away}  ({dt})")

        # Mostrar previsão dos próximos jogos dessas seleções
        proximos = [
            m for m in self.schedule
            if not m["played"] and
            (m["home_team"] in (home, away) or m["away_team"] in (home, away))
        ]
        if proximos:
            prox = proximos[0]
            dt2  = datetime.strptime(prox["date"], "%Y-%m-%d").strftime("%d/%m")
            print(f"\n  Próximo jogo registrado:")
            print(f"  {dt2}  {prox['home_team']} vs {prox['away_team']}")

        _pause()

    def _pedir_numero(self, prompt: str, minv: float, maxv: float) -> Optional[float]:
        for _ in range(3):
            resp = _ask(prompt)
            try:
                v = float(resp.replace(",", "."))
                if minv <= v <= maxv:
                    return v
                print(f"  Valor fora do esperado ({minv}–{maxv}).")
            except ValueError:
                print("  Digite um número (ex: 1.8).")
        return None

    def _pedir_inteiro(self, prompt: str, minv: int, maxv: int) -> Optional[int]:
        for _ in range(3):
            resp = _ask(prompt)
            try:
                v = int(resp)
                if minv <= v <= maxv:
                    return v
                print(f"  Valor fora do esperado ({minv}–{maxv}).")
            except ValueError:
                print("  Digite um número inteiro.")
        return None

    def _escolher_jogo(self, jogos: List[Dict], prompt: str) -> Optional[Dict]:
        for i, m in enumerate(jogos[:15], 1):
            dt = datetime.strptime(m["date"], "%Y-%m-%d").strftime("%d/%m")
            hs = m.get("home_score", "?")
            as_= m.get("away_score", "?")
            print(f"  [{i:>2}] {dt}  {m['home_team']} {hs}x{as_} {m['away_team']}")
        resp = _ask(f"{prompt} (número) → ")
        if resp.isdigit():
            idx = int(resp) - 1
            if 0 <= idx < len(jogos[:15]):
                return jogos[idx]
        return None

    # ── Fluxo: GRUPOS ──────────────────────────────────────────────

    def _flow_grupos(self):
        _cls()
        self._header()
        print(format_current_standings(self.schedule, self.groups))
        _pause()

    # ── Fluxo: SIMULAR ─────────────────────────────────────────────

    def _flow_simular(self):
        _cls()
        self._header()
        print("  SIMULAÇÃO DA FASE DE GRUPOS\n")
        print("  Vai simular 50.000 cenários possíveis da fase de grupos.")
        print("  Jogos já realizados usam o resultado real.")
        print("  Jogos futuros são sorteados pelo modelo.\n")

        n_jogados = sum(1 for m in self.schedule if m["played"])
        print(f"  Status: {n_jogados}/72 jogos realizados\n")

        if not _yn("  Iniciar simulação?"):
            return

        print(f"\n  Simulando 50.000 cenários...", end="", flush=True)
        results = simulate_groups(
            self.model, self.schedule, self.groups,
            n_sims=50_000, seed=42
        )
        # O simulate_groups já imprime "OK"
        print(format_group_simulation(results, self.groups))
        _pause()

    # ── Fluxo: RANKING ─────────────────────────────────────────────

    def _flow_ranking(self):
        _cls()
        self._header()
        print("  RANKING DE FORÇA – 48 SELEÇÕES DA COPA 2026")
        print("  (ATK = ataque | DEF = defesa | FORÇA = ATK + DEF | maior = melhor)\n")

        ratings = self.model.team_ratings(filter_teams=self.wc_teams)

        print(f"  {'#':<3} {'Seleção':<28} {'ATK':>6}  {'DEF':>6}  {'FORÇA':>6}")
        print(f"  {'─'*3} {'─'*28} {'─'*6}  {'─'*6}  {'─'*6}")
        for i, r in enumerate(ratings, 1):
            marcador = " *" if i <= 8 else "  "
            print(f"  {i:<3} {r['team']:<28} {r['attack']:>+6.3f}  "
                  f"{r['defense']:>+6.3f}  {r['forca']:>+6.3f}{marcador}")
        print(f"\n  * Top 8 mais fortes")
        mu_str = f"μ={self.model.mu:.3f}, λ_avg={__import__('math').exp(self.model.mu):.2f} gols/time/jogo"
        print(f"  Modelo: {self.model.n_matches} partidas | {mu_str}")
        print(SEP)

        # Oferecer previsão de um jogo
        if _yn("\n  Quer ver a previsão de algum jogo?"):
            self._flow_prever()
        # senão volta ao menu
        return

    # ── Fluxo: ODDS ────────────────────────────────────────────────

    def _flow_odds(self, initial_input: str = ""):
        while True:
            _cls()
            self._header()
            print("  ODDS DE MERCADO  (prior de calibração)\n")

            entries = load_odds()
            n_jogados = sum(1 for m in self.schedule if not m["played"])

            if entries:
                print(f"  Odds cadastradas ({len(entries)}):\n")
                print(f"  {'Partida':<38} {'1':>6} {'X':>6} {'2':>6}  {'Vig':>5}  Atualizado")
                print(f"  {'─'*38} {'─'*6} {'─'*6} {'─'*6}  {'─'*5}  {'─'*10}")
                for e in entries:
                    mkt = implied_probs(e["odds_h"], e["odds_d"], e["odds_a"])
                    matchup = f"{e['home']} vs {e['away']}"
                    upd = e.get("updated", "—")
                    print(f"  {matchup:<38} {e['odds_h']:>6.2f} {e['odds_d']:>6.2f}"
                          f" {e['odds_a']:>6.2f}  {mkt['vig_pct']:>4.1f}%  {upd}")
                print()
            else:
                print("  Nenhuma odd cadastrada ainda.\n")

            print("  O que quer fazer?")
            print("  [1] Inserir/atualizar odds de uma partida")
            print("  [2] Ver previsão de um jogo com odds")
            print("  [V] Voltar\n")

            resp = _ask("  → ")
            t = resp.strip().lower()

            if t in ("v", "voltar", "sair", "q"):
                return
            elif t in ("1", "inserir", "atualizar"):
                self._flow_inserir_odds()
            elif t in ("2", "prever", "ver"):
                self._flow_prever("")
            else:
                # Tentar interpretar como times
                teams = _extract_two_teams(resp, self._search)
                if teams:
                    self._flow_inserir_odds_times(teams)
                else:
                    return

    def _flow_inserir_odds(self):
        """Solicita partida e odds ao usuário."""
        _cls()
        self._header()
        print("  INSERIR ODDS DE MERCADO\n")

        # Mostrar próximos jogos
        hoje = __import__("datetime").date.today().isoformat()
        proximos = [m for m in self.schedule if not m["played"] and m["date"] >= hoje][:12]

        if proximos:
            print("  Próximas partidas da Copa 2026:\n")
            opcoes = []
            for m in proximos:
                opcoes.append(m)
                idx = len(opcoes)
                dt = __import__("datetime").datetime.strptime(
                    m["date"], "%Y-%m-%d").strftime("%d/%m")
                city = f" — {m['city']}" if m.get("city") else ""
                existing = find_match_odds(m["home_team"], m["away_team"])
                flag = "  ✓" if existing else ""
                print(f"  [{idx:>2}] {dt}  {m['home_team']} vs {m['away_team']}{city}{flag}")
            print()

            resp = _ask("  Qual partida? (número ou nomes das seleções) → ")
            if _parse_intent(resp) == "sair":
                return

            jogo = None
            if resp.strip().isdigit():
                idx = int(resp.strip()) - 1
                if 0 <= idx < len(opcoes):
                    jogo = opcoes[idx]
            if jogo is None:
                teams = _extract_two_teams(resp, self._search)
                if teams:
                    for m in opcoes:
                        if m["home_team"] in teams or m["away_team"] in teams:
                            jogo = m
                            break

            if jogo is None:
                print("  Partida não identificada.")
                _pause()
                return

            home = jogo["home_team"]
            away = jogo["away_team"]
        else:
            # Pedir manualmente
            home = self._pedir_time("  Seleção da casa → ")
            if not home:
                return
            away = self._pedir_time(f"  Oponente de {home} → ")
            if not away:
                return

        self._flow_inserir_odds_times([home, away])

    def _flow_inserir_odds_times(self, teams):
        """Solicita odds para um par de times específico."""
        if len(teams) < 2:
            return
        home, away = teams[0], teams[1]

        existing = find_match_odds(home, away)
        if existing:
            print(f"\n  Odds existentes: {home} vs {away}")
            print(f"  {existing['odds_h']:.2f} / {existing['odds_d']:.2f}"
                  f" / {existing['odds_a']:.2f}  ({existing.get('source','?')}"
                  f"  {existing.get('updated','')})")
            if not _yn("  Atualizar?"):
                return

        print(f"\n  Odds decimais para  {home} vs {away}")
        print("  (formato: 1.85 para odd de 1,85)\n")

        source_inp = _ask("  Fonte (Enter = Bet365) → ").strip()
        source = source_inp if source_inp else "Bet365"

        oh = self._pedir_numero(f"  Odd vitória {home} (ex: 1.90): ", 1.01, 50.0)
        if oh is None:
            return
        od = self._pedir_numero("  Odd empate (ex: 3.40): ", 1.01, 50.0)
        if od is None:
            return
        oa = self._pedir_numero(f"  Odd vitória {away} (ex: 4.20): ", 1.01, 50.0)
        if oa is None:
            return

        mkt = implied_probs(oh, od, oa)
        print(f"\n  Probs implícitas (vig removida: {mkt['vig_pct']:.1f}%)")
        print(f"  {home}: {mkt['home']:.1%}  |  Empate: {mkt['draw']:.1%}"
              f"  |  {away}: {mkt['away']:.1%}")

        if not _yn("\n  Confirmar?"):
            return

        entry = {
            "home":    home,
            "away":    away,
            "odds_h":  oh,
            "odds_d":  od,
            "odds_a":  oa,
            "source":  source,
            "updated": __import__("datetime").date.today().isoformat(),
        }
        save_odds_entry(entry)
        print(f"\n  Odds salvas! Na próxima previsão de {home} vs {away}")
        print(f"  aparecerá a seção de comparação mercado/modelo.")
        _pause()

    # ── Ponto de entrada ───────────────────────────────────────────

    def run(self):
        _cls()
        print(SEP2)
        print("  SIMULADOR COPA DO MUNDO FIFA 2026")
        print("  Carregando dados e modelo...")
        print(SEP2)
        self._load()

        try:
            while True:
                self._menu_principal()
        except (SystemExit, KeyboardInterrupt):
            _cls()
            print(f"\n  {SEP}")
            print("  Simulador encerrado. Até a próxima!")
            print(f"  {SEP}\n")


# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    SimuladorConversacional().run()
