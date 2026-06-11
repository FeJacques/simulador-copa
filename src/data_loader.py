"""
Carrega e processa todas as fontes de dados:
- results.csv  (histórico de jogos)
- StatsBomb open-data (xG por partida)
- wc2026_stats.json  (resultados inseridos pelo usuário)
"""
import json
import os
import csv
from datetime import datetime
from collections import defaultdict
from typing import List, Dict, Optional
import sys

sys.path.insert(0, os.path.dirname(__file__))
from weights import match_weight, match_opponent_factor

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATSBOMB   = os.path.join(BASE_DIR, "open-data-master", "data")
CACHE_DIR   = os.path.join(BASE_DIR, "cache")
WC2026_FILE = os.path.join(BASE_DIR, "wc2026_stats.json")

os.makedirs(CACHE_DIR, exist_ok=True)

# Normalização de nomes de seleções (inglês, português, variantes)
_NAME_MAP = {
    # Inglês – variantes
    "USA": "United States",
    "US": "United States",
    "Korea Republic": "South Korea",
    "Republic of Korea": "South Korea",
    "IR Iran": "Iran",
    "Côte d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "Congo DR": "DR Congo",
    "Democratic Republic of the Congo": "DR Congo",
    "Curacao": "Curaçao",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Czechia": "Czech Republic",
    # Português → inglês (para conveniência do usuário)
    "Brasil": "Brazil",
    "Alemanha": "Germany",
    "França": "France",
    "Franca": "France",
    "Espanha": "Spain",
    "Holanda": "Netherlands",
    "Países Baixos": "Netherlands",
    "Paises Baixos": "Netherlands",
    "Bélgica": "Belgium",
    "Belgica": "Belgium",
    "Itália": "Italy",
    "Italia": "Italy",
    "Suíça": "Switzerland",
    "Suica": "Switzerland",
    "Suécia": "Sweden",
    "Suecia": "Sweden",
    "Dinamarca": "Denmark",
    "Polônia": "Poland",
    "Polonia": "Poland",
    "Áustria": "Austria",
    "Austria": "Austria",
    "Turquia": "Turkey",
    "Sérvia": "Serbia",
    "Serbia": "Serbia",
    "Croácia": "Croatia",
    "Croacia": "Croatia",
    "Eslováquia": "Slovakia",
    "Eslovénia": "Slovenia",
    "Noruega": "Norway",
    "República Tcheca": "Czech Republic",
    "Republica Tcheca": "Czech Republic",
    "Hungria": "Hungary",
    "Albânia": "Albania",
    "Albania": "Albania",
    "Geórgia": "Georgia",
    "Georgia": "Georgia",
    "Escócia": "Scotland",
    "Escocia": "Scotland",
    "Bosnía e Herzegovina": "Bosnia and Herzegovina",
    "Bosnia e Herzegovina": "Bosnia and Herzegovina",
    "Marrocos": "Morocco",
    "Senegal": "Senegal",
    "Nigéria": "Nigeria",
    "Nigeria": "Nigeria",
    "Egito": "Egypt",
    "África do Sul": "South Africa",
    "Africa do Sul": "South Africa",
    "Congo RD": "DR Congo",
    "República Democrática do Congo": "DR Congo",
    "Argélia": "Algeria",
    "Argelia": "Algeria",
    "Cabo Verde": "Cape Verde",
    "Camarões": "Cameroon",
    "Camaroes": "Cameroon",
    "Costa do Marfim": "Ivory Coast",
    "Japão": "Japan",
    "Japao": "Japan",
    "Coreia do Sul": "South Korea",
    "Irã": "Iran",
    "Ira": "Iran",
    "Arábia Saudita": "Saudi Arabia",
    "Arabia Saudita": "Saudi Arabia",
    "Austrália": "Australia",
    "Australia": "Australia",
    "Iraque": "Iraq",
    "Jordânia": "Jordan",
    "Jordania": "Jordan",
    "Uzbequistão": "Uzbekistan",
    "Uzbequistao": "Uzbekistan",
    "Nova Zelândia": "New Zealand",
    "Nova Zelandia": "New Zealand",
    "Estados Unidos": "United States",
    "EUA": "United States",
    "México": "Mexico",
    "Uruguai": "Uruguay",
    "Colômbia": "Colombia",
    "Colombia": "Colombia",
    "Equador": "Ecuador",
    "Venezuela": "Venezuela",
    "Chile": "Chile",
    "Bolívia": "Bolivia",
    "Bolivia": "Bolivia",
    "Peru": "Peru",
    "Paraguai": "Paraguay",
    "Panamá": "Panama",
    "Panama": "Panama",
    "Haiti": "Haiti",
    "Qatar": "Qatar",
    "Tunísia": "Tunisia",
    "Tunisia": "Tunisia",
    "Gana": "Ghana",
    "Suázilandia": "Eswatini",
    "Portugal": "Portugal",
    "Inglaterra": "England",
    "Argentina": "Argentina",
    "Curaçao": "Curaçao",
}

def normalize_team(name: str) -> str:
    return _NAME_MAP.get(name, name)


# Competições internacionais disponíveis no StatsBomb
_SB_COMPETITIONS = [
    {"cid": 43,   "sid": 106, "label": "Copa do Mundo 2022"},
    {"cid": 43,   "sid": 3,   "label": "Copa do Mundo 2018"},
    {"cid": 55,   "sid": 282, "label": "UEFA Euro 2024"},
    {"cid": 55,   "sid": 43,  "label": "UEFA Euro 2020"},
    {"cid": 223,  "sid": 282, "label": "Copa América 2024"},
    {"cid": 1267, "sid": 107, "label": "Copa África 2023"},
]


def build_xg_cache(force: bool = False) -> Dict:
    """
    Processa eventos StatsBomb e extrai xG por partida.
    Usa cache em cache/xg_cache.json para execuções subsequentes.
    """
    cache_path = os.path.join(CACHE_DIR, "xg_cache.json")

    if not force and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("Processando dados StatsBomb (xG)... aguarde ~30 segundos.")
    xg_data = {}
    events_dir = os.path.join(STATSBOMB, "events")

    for comp in _SB_COMPETITIONS:
        matches_file = os.path.join(
            STATSBOMB, "matches", str(comp["cid"]), f"{comp['sid']}.json"
        )
        if not os.path.exists(matches_file):
            continue

        with open(matches_file, "r", encoding="utf-8") as f:
            matches = json.load(f)

        processed = 0
        for match in matches:
            mid   = match["match_id"]
            efile = os.path.join(events_dir, f"{mid}.json")
            if not os.path.exists(efile):
                continue

            home = normalize_team(match["home_team"]["home_team_name"])
            away = normalize_team(match["away_team"]["away_team_name"])

            with open(efile, "r", encoding="utf-8") as f:
                events = json.load(f)

            home_xg = home_shots = away_xg = away_shots = 0.0
            for ev in events:
                if ev.get("type", {}).get("name") != "Shot":
                    continue
                team = normalize_team(ev.get("team", {}).get("name", ""))
                xg   = ev.get("shot", {}).get("statsbomb_xg", 0.0) or 0.0
                if team == home:
                    home_xg    += xg
                    home_shots += 1
                else:
                    away_xg    += xg
                    away_shots += 1

            key = f"{match['match_date']}|{home}|{away}"
            xg_data[key] = {
                "match_id":    mid,
                "competition": comp["label"],
                "home_team":   home,
                "away_team":   away,
                "date":        match["match_date"],
                "home_score":  match.get("home_score"),
                "away_score":  match.get("away_score"),
                "home_xg":     round(home_xg, 3),
                "away_xg":     round(away_xg, 3),
                "home_shots":  int(home_shots),
                "away_shots":  int(away_shots),
            }
            processed += 1

        print(f"  {comp['label']}: {processed} jogos com xG")

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(xg_data, f, ensure_ascii=False, indent=2)

    print(f"Cache salvo: {len(xg_data)} partidas com dados xG.")
    return xg_data


def _load_former_names() -> Dict[str, str]:
    path = os.path.join(BASE_DIR, "former_names.csv")
    mapping = {}
    if not os.path.exists(path):
        return mapping
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mapping[row["former"]] = row["current"]
    return mapping


def _load_wc2026_extra() -> Dict:
    if not os.path.exists(WC2026_FILE):
        return {}
    with open(WC2026_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    result = {}
    for m in data.get("matches", []):
        key = f"{m['date']}|{m['home_team']}|{m['away_team']}"
        result[key] = m
    return result


def load_matches(cutoff_date: str = "2016-06-01") -> List[Dict]:
    """
    Retorna lista de partidas com pesos calculados, prontas para calibração.
    Inclui xG quando disponível nos dados StatsBomb.
    Exclui jogos da Copa 2026 ainda sem placar.
    """
    cutoff    = datetime.strptime(cutoff_date, "%Y-%m-%d")
    reference = datetime.now()

    xg_cache    = build_xg_cache()
    former_names = _load_former_names()
    wc2026_extra = _load_wc2026_extra()

    def resolve(name: str) -> str:
        name = normalize_team(name)
        return former_names.get(name, name)

    matches = []
    results_csv = os.path.join(BASE_DIR, "results.csv")

    with open(results_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            date_str = row["date"]
            try:
                match_date = datetime.strptime(date_str, "%Y-%m-%d")
            except ValueError:
                continue

            if match_date < cutoff:
                continue

            home_raw = row["home_score"]
            away_raw = row["away_score"]
            if home_raw == "NA" or away_raw == "NA":
                continue  # jogo ainda não realizado

            home  = resolve(row["home_team"])
            away  = resolve(row["away_team"])
            tourn = row["tournament"]
            neutral = row.get("neutral", "FALSE").upper() == "TRUE"
            is_wc2026 = (tourn == "FIFA World Cup" and match_date.year == 2026)

            home_score = int(home_raw)
            away_score = int(away_raw)

            if is_wc2026:
                weight = 1.5  # peso extra para resultados da Copa 2026
            else:
                weight = match_weight(match_date, tourn, reference)
                if weight < 0.01:
                    continue
                weight *= match_opponent_factor(home, away)

            # Buscar xG no cache StatsBomb
            key     = f"{date_str}|{home}|{away}"
            xg_info = xg_cache.get(key, {})

            # Buscar xG nos dados inseridos pelo usuário (Copa 2026)
            if is_wc2026 and key in wc2026_extra:
                extra   = wc2026_extra[key]
                xg_info = {
                    "home_xg":    extra.get("home_xg"),
                    "away_xg":    extra.get("away_xg"),
                    "home_shots": extra.get("home_shots"),
                    "away_shots": extra.get("away_shots"),
                }

            matches.append({
                "date":       date_str,
                "home_team":  home,
                "away_team":  away,
                "home_score": home_score,
                "away_score": away_score,
                "tournament": tourn,
                "neutral":    neutral or is_wc2026,
                "weight":     weight,
                "home_xg":    xg_info.get("home_xg"),
                "away_xg":    xg_info.get("away_xg"),
                "home_shots": xg_info.get("home_shots"),
                "away_shots": xg_info.get("away_shots"),
                "is_wc2026":  is_wc2026,
            })

    return matches


def load_wc2026_schedule() -> List[Dict]:
    """Retorna os 72 jogos da fase de grupos da Copa 2026."""
    former_names = _load_former_names()
    wc2026_extra = _load_wc2026_extra()

    def resolve(name: str) -> str:
        name = normalize_team(name)
        return former_names.get(name, name)

    schedule = []
    results_csv = os.path.join(BASE_DIR, "results.csv")

    with open(results_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["tournament"] != "FIFA World Cup":
                continue
            try:
                d = datetime.strptime(row["date"], "%Y-%m-%d")
            except ValueError:
                continue
            if d.year != 2026:
                continue

            home = resolve(row["home_team"])
            away = resolve(row["away_team"])
            key  = f"{row['date']}|{home}|{away}"
            extra = wc2026_extra.get(key, {})

            if extra:
                h_score = extra.get("home_score")
                a_score = extra.get("away_score")
                played  = True
            elif row["home_score"] != "NA":
                h_score = int(row["home_score"])
                a_score = int(row["away_score"])
                played  = True
            else:
                h_score = None
                a_score = None
                played  = False

            schedule.append({
                "date":       row["date"],
                "home_team":  home,
                "away_team":  away,
                "home_score": h_score,
                "away_score": a_score,
                "city":       row.get("city", ""),
                "country":    row.get("country", ""),
                "home_xg":    extra.get("home_xg"),
                "away_xg":    extra.get("away_xg"),
                "played":     played,
            })

    return schedule


_WC2026_GROUPS: Dict[str, List[str]] = {
    "A": ["Czech Republic", "Mexico", "South Africa", "South Korea"],
    "B": ["Bosnia and Herzegovina", "Canada", "Qatar", "Switzerland"],
    "C": ["Brazil", "Haiti", "Morocco", "Scotland"],
    "D": ["Australia", "Paraguay", "Turkey", "United States"],
    "E": ["Curaçao", "Ecuador", "Germany", "Ivory Coast"],
    "F": ["Japan", "Netherlands", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Cape Verde", "Saudi Arabia", "Spain", "Uruguay"],
    "I": ["France", "Iraq", "Norway", "Senegal"],
    "J": ["Algeria", "Argentina", "Austria", "Jordan"],
    "K": ["Colombia", "DR Congo", "Portugal", "Uzbekistan"],
    "L": ["Croatia", "England", "Ghana", "Panama"],
}


def detect_groups(schedule: List[Dict]) -> Dict[str, List[str]]:
    """Retorna os grupos oficiais da Copa 2026."""
    # Resolve nomes que possam estar normalizados no schedule
    former_names = _load_former_names()
    def resolve(name: str) -> str:
        name = normalize_team(name)
        return former_names.get(name, name)

    # Monta conjunto de times presentes no calendário
    teams_in_schedule = set()
    for m in schedule:
        teams_in_schedule.add(m["home_team"])
        teams_in_schedule.add(m["away_team"])

    if teams_in_schedule:
        return _WC2026_GROUPS

    # Fallback: detecção automática (não deveria acontecer)
    opponents = defaultdict(set)
    for m in schedule:
        opponents[m["home_team"]].add(m["away_team"])
        opponents[m["away_team"]].add(m["home_team"])

    groups = {}
    assigned = set()
    letter = ord("A")

    for team in sorted(opponents.keys()):
        if team in assigned:
            continue
        group = sorted([team] + list(opponents[team]))
        if len(group) == 4:
            groups[chr(letter)] = group
            assigned.update(group)
            letter += 1

    return groups


def get_all_wc2026_teams() -> List[str]:
    schedule = load_wc2026_schedule()
    teams = set()
    for m in schedule:
        teams.add(m["home_team"])
        teams.add(m["away_team"])
    return sorted(teams)
