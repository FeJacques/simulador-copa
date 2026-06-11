"""
Pesos por torneio e decaimento temporal para o modelo Dixon-Coles.
"""
import math
from datetime import datetime
from typing import Dict

TOURNAMENT_WEIGHTS = {
    "FIFA World Cup": 1.00,
    "Copa América": 0.85,
    "Copa America": 0.85,
    "UEFA Euro": 0.85,
    "AFC Asian Cup": 0.85,
    "African Cup of Nations": 0.85,
    "FIFA Confederations Cup": 0.80,
    "Confederations Cup": 0.80,
    "Gold Cup": 0.75,
    "FIFA World Cup qualification": 0.65,
    "UEFA Euro qualification": 0.60,
    "UEFA Nations League": 0.60,
    "CONCACAF Nations League": 0.55,
    "CONCACAF Nations League qualification": 0.40,
    "Friendly": 0.35,
    "FIFA Series": 0.35,
    "Kirin Challenge Cup": 0.35,
    "Kirin Cup": 0.35,
    "King's Cup": 0.35,
    "Intercontinental Cup": 0.35,
    "Superclásico de las Américas": 0.55,
    "CONMEBOL-UEFA Cup of Champions": 0.55,
}

DEFAULT_WEIGHT = 0.45
MIN_WEIGHT = 0.25  # floor for very minor tournaments

# Ranking FIFA masculino – snapshot junho 2026.
# Usado para ponderar partidas pelo nível dos adversários envolvidos.
FIFA_RANKING: Dict[str, int] = {
    "Argentina": 1, "Spain": 2, "France": 3, "England": 4, "Portugal": 5,
    "Brazil": 6, "Morocco": 7, "Netherlands": 8, "Belgium": 9, "Germany": 10,
    "Croatia": 11, "Italy": 12, "Colombia": 13, "Mexico": 14, "Senegal": 15,
    "Uruguay": 16, "United States": 17, "Japan": 18, "Switzerland": 19, "Iran": 20,
    "Denmark": 21, "Turkey": 22, "Ecuador": 23, "Austria": 24, "South Korea": 25,
    "Nigeria": 26, "Australia": 27, "Algeria": 28, "Egypt": 29, "Canada": 30,
    "Norway": 31, "Ukraine": 32, "Ivory Coast": 33, "Panama": 34, "Russia": 35,
    "Poland": 36, "Wales": 37, "Sweden": 38, "Hungary": 39, "Czech Republic": 40,
    "Paraguay": 41, "Scotland": 42, "Serbia": 43, "Cameroon": 44, "Tunisia": 45,
    "DR Congo": 46, "Slovakia": 47, "Greece": 48, "Venezuela": 49, "Uzbekistan": 50,
    "Chile": 51, "Peru": 52, "Costa Rica": 53, "Romania": 54, "Mali": 55,
    "Qatar": 56, "Iraq": 57, "Republic of Ireland": 58, "Slovenia": 59,
    "South Africa": 60, "Saudi Arabia": 61, "Burkina Faso": 62, "Jordan": 63,
    "Bosnia and Herzegovina": 64, "Honduras": 65, "Albania": 66, "Cape Verde": 67,
    "United Arab Emirates": 68, "North Macedonia": 69, "Northern Ireland": 70,
    "Jamaica": 71, "Georgia": 72, "Ghana": 73, "Iceland": 74, "Finland": 75,
    "Israel": 76, "Bolivia": 77, "Kosovo": 78, "Oman": 79, "Montenegro": 80,
    "Guinea": 81, "Curaçao": 82, "Haiti": 83, "Syria": 84, "New Zealand": 85,
    "Gabon": 86, "Bulgaria": 87, "Angola": 88, "Uganda": 89, "Zambia": 90,
    "China PR": 91, "Bahrain": 92, "Benin": 93, "Thailand": 94, "Palestine": 95,
    "Belarus": 96, "Guatemala": 97, "Luxembourg": 98, "Vietnam": 99, "El Salvador": 100,
}
DEFAULT_FIFA_RANK = 130  # seleções sem ranking explícito


def opponent_strength_factor(rank: int) -> float:
    """
    Multiplica o peso de uma partida pela força média dos adversários.
    Top 10 → 1.40, top 30 → 1.20, top 60 → 1.00, top 100 → 0.85, abaixo → 0.70.
    A curva é suave para não distorcer demais seleções de fronteira.
    """
    if rank <= 10:  return 1.40
    if rank <= 20:  return 1.30
    if rank <= 30:  return 1.20
    if rank <= 50:  return 1.10
    if rank <= 70:  return 1.00
    if rank <= 100: return 0.85
    if rank <= 130: return 0.75
    return 0.65


def match_opponent_factor(home: str, away: str) -> float:
    """Fator médio de força dos dois times envolvidos na partida."""
    rank_h = FIFA_RANKING.get(home, DEFAULT_FIFA_RANK)
    rank_a = FIFA_RANKING.get(away, DEFAULT_FIFA_RANK)
    return (opponent_strength_factor(rank_h) + opponent_strength_factor(rank_a)) / 2.0


def get_tournament_weight(tournament: str) -> float:
    if tournament in TOURNAMENT_WEIGHTS:
        return TOURNAMENT_WEIGHTS[tournament]
    t = tournament.lower()
    if "world cup" in t and "qualif" in t:
        return 0.65
    if "world cup" in t:
        return 1.00
    if "copa america" in t or "copa américa" in t:
        return 0.85
    if "euro" in t and "qualif" in t:
        return 0.60
    if ("uefa" in t or "euro" in t) and "nation" in t:
        return 0.60
    if "euro" in t:
        return 0.85
    if "nations league" in t and "concacaf" in t:
        return 0.55
    if "nations league" in t:
        return 0.60
    if "african cup" in t and "qualif" in t:
        return 0.45
    if "african cup" in t or "afcon" in t:
        return 0.85
    if "asian cup" in t and "qualif" in t:
        return 0.45
    if "asian cup" in t:
        return 0.85
    if "gold cup" in t and "qualif" in t:
        return 0.40
    if "gold cup" in t:
        return 0.75
    if "confeder" in t:
        return 0.80
    if "friendly" in t:
        return 0.35
    return DEFAULT_WEIGHT


def temporal_decay(match_date: datetime, reference_date: datetime) -> float:
    """Decaimento exponencial: e^(-0.25 * anos_atras). Jogo de 10 anos vale ~8%."""
    years_ago = (reference_date - match_date).days / 365.25
    return math.exp(-0.25 * max(0.0, years_ago))


def match_weight(match_date: datetime, tournament: str,
                 reference_date: datetime) -> float:
    """Peso final = peso_torneio × decaimento_temporal."""
    return get_tournament_weight(tournament) * temporal_decay(match_date, reference_date)
