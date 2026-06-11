"""
Mercado de apostas como prior de calibração.

As odds sintetizam informação que o modelo não tem (lesões, escalações, clima).
Usamos como prior fraco: blend ponderado com as probabilidades do modelo.

Fluxo:
  1. odds.json armazena odds decimais (Bet365/Betano) por partida
  2. implied_probs() remove o vig (margem da casa) → probabilidades limpas
  3. blend() combina modelo (70%) + mercado (30%) → prob_blend

Referência: Dixon & Pope (2004), "The value of statistical forecasts in the UK
association football betting market".
"""
import json
import os
from typing import Dict, List, Optional, Tuple

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ODDS_FILE  = os.path.join(BASE_DIR, "odds.json")

BLEND_ALPHA = 0.30  # peso do mercado (0 = só modelo, 1 = só mercado)


# ── I/O ──────────────────────────────────────────────────────────────

def load_odds() -> List[Dict]:
    """Retorna lista de entradas de odds salvas em odds.json."""
    if not os.path.exists(ODDS_FILE):
        return []
    with open(ODDS_FILE, "r", encoding="utf-8") as f:
        return json.load(f).get("matches", [])


def save_odds_entry(entry: Dict) -> None:
    """Adiciona ou substitui odds de uma partida em odds.json."""
    data = {"matches": load_odds()}
    key = (entry["home"].lower(), entry["away"].lower())
    data["matches"] = [
        m for m in data["matches"]
        if (m["home"].lower(), m["away"].lower()) != key
    ]
    data["matches"].append(entry)
    with open(ODDS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ── Busca ─────────────────────────────────────────────────────────────

def find_match_odds(home: str, away: str) -> Optional[Dict]:
    """
    Busca odds para a partida home vs away.
    Aceita tanto home vs away quanto away vs home.
    """
    entries = load_odds()
    h_l, a_l = home.lower(), away.lower()
    for e in entries:
        eh, ea = e["home"].lower(), e["away"].lower()
        if (eh == h_l and ea == a_l):
            return e
        # Caso a ordem esteja invertida: troca h/d/a
        if (eh == a_l and ea == h_l):
            return {
                **e,
                "home":   e["away"],
                "away":   e["home"],
                "odds_h": e["odds_a"],
                "odds_a": e["odds_h"],
                "_inverted": True,
            }
    return None


# ── Cálculos ──────────────────────────────────────────────────────────

def implied_probs(odds_h: float, odds_d: float, odds_a: float) -> Dict:
    """
    Converte odds decimais → probabilidades implícitas sem vig.

    Remove a margem da casa normalizando pela soma dos inversos.
    Retorna dict com home, draw, away e o percentual de vig.
    """
    inv_h = 1.0 / odds_h
    inv_d = 1.0 / odds_d
    inv_a = 1.0 / odds_a
    overround = inv_h + inv_d + inv_a  # > 1.0 → margem da casa
    vig_pct = (overround - 1.0) * 100.0

    prob_h = inv_h / overround
    prob_d = inv_d / overround
    prob_a = inv_a / overround

    return {
        "home": prob_h,
        "draw": prob_d,
        "away": prob_a,
        "vig_pct": vig_pct,
        "overround": overround,
    }


def blend(model_h: float, model_d: float, model_a: float,
          market_h: float, market_d: float, market_a: float,
          alpha: float = BLEND_ALPHA) -> Dict:
    """
    Blend linear entre modelo e mercado.

    alpha = peso do mercado (padrão 30%).
    Retorna probabilidades blendadas e diferenças para análise de valor.
    """
    b_h = (1 - alpha) * model_h + alpha * market_h
    b_d = (1 - alpha) * model_d + alpha * market_d
    b_a = (1 - alpha) * model_a + alpha * market_a

    # Normalizar (soma deve ser 1, mas garante robustez)
    total = b_h + b_d + b_a
    b_h /= total
    b_d /= total
    b_a /= total

    return {
        "home": b_h,
        "draw": b_d,
        "away": b_a,
        # diferença modelo − mercado (positivo = modelo favorece mais que o mercado)
        "edge_h": model_h - market_h,
        "edge_d": model_d - market_d,
        "edge_a": model_a - market_a,
    }


def format_odds_section(home: str, away: str,
                         model_h: float, model_d: float, model_a: float,
                         odds_entry: Dict) -> str:
    """
    Formata seção de comparação mercado vs modelo para exibição.
    Retorna string multi-linha pronta para print.
    """
    source  = odds_entry.get("source", "Mercado")
    updated = odds_entry.get("updated", "")
    oh = odds_entry["odds_h"]
    od = odds_entry["odds_d"]
    oa = odds_entry["odds_a"]

    mkt = implied_probs(oh, od, oa)
    bl  = blend(model_h, model_d, model_a,
                mkt["home"], mkt["draw"], mkt["away"])

    lines = []
    sep = "─" * 52

    lines.append(f"\n  MERCADO vs MODELO  ({source})")

    vig_info = f"vig removida: {mkt['vig_pct']:.1f}%"
    upd_info = f"  |  atualizado: {updated}" if updated else ""
    lines.append(f"  odds: {oh:.2f} / {od:.2f} / {oa:.2f}  ({vig_info}{upd_info})")
    lines.append(f"  blend = {int((1-BLEND_ALPHA)*100)}% modelo + {int(BLEND_ALPHA*100)}% mercado")
    lines.append("")
    lines.append(f"  {'':26}  {'Mercado':>7}  {'Modelo':>7}  {'Blend':>7}")
    lines.append(f"  {'─'*26}  {'─'*7}  {'─'*7}  {'─'*7}")

    rows = [
        (f"{home} vence", mkt["home"], model_h, bl["home"], bl["edge_h"]),
        ("Empate",        mkt["draw"], model_d, bl["draw"], bl["edge_d"]),
        (f"{away} vence", mkt["away"], model_a, bl["away"], bl["edge_a"]),
    ]

    for label, m_prob, mod_prob, b_prob, edge in rows:
        # Indicador de valor: modelo discorda do mercado por mais de 3pp
        if edge > 0.03:
            flag = "  ↑ modelo"
        elif edge < -0.03:
            flag = "  ↓ mercado"
        else:
            flag = ""
        lines.append(
            f"  {label:<26}  {m_prob:>6.1%}   {mod_prob:>6.1%}   {b_prob:>6.1%}{flag}"
        )

    lines.append(sep)
    return "\n".join(lines)
