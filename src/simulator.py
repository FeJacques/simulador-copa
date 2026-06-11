"""
Simulações de partidas e fase de grupos (Monte Carlo).
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict


# ------------------------------------------------------------------
# Formatação de previsão de uma partida
# ------------------------------------------------------------------

def _bar(p: float, width: int = 24) -> str:
    filled = int(round(p * width))
    return "█" * filled + "░" * (width - filled)


def format_prediction(pred: Dict, xg_home: Optional[float] = None,
                       xg_away: Optional[float] = None,
                       odds_entry: Optional[Dict] = None) -> str:
    h = pred["home_team"]
    a = pred["away_team"]
    lh = pred["lambda_home"]
    la = pred["lambda_away"]

    lines = []
    sep = "─" * 52

    lines.append(sep)
    lines.append(f"  PREVISÃO: {h.upper()} vs {a.upper()}")
    venue = "Sede Neutra" if pred["neutral"] else "Vantagem de Casa"
    lines.append(f"  Copa do Mundo FIFA 2026  ({venue})")
    lines.append(sep)

    # Gols esperados
    lines.append(f"\n  GOLS ESPERADOS")
    lines.append(f"  {h:<22}  {lh:>5.2f}  vs  {la:<5.2f}  {a}")

    if xg_home is not None and xg_away is not None:
        lines.append(f"  xG histórico StatsBomb:  "
                     f"{xg_home:.2f} (casa)  |  {xg_away:.2f} (fora)")

    # Probabilidades
    ph = pred["prob_home"]
    pd = pred["prob_draw"]
    pa = pred["prob_away"]
    lines.append(f"\n  RESULTADO")
    lines.append(f"  {h:<22} vence  {ph:>5.1%}  {_bar(ph)}")
    lines.append(f"  {'Empate':<22}        {pd:>5.1%}  {_bar(pd)}")
    lines.append(f"  {a:<22} vence  {pa:>5.1%}  {_bar(pa)}")

    # Top-5 placares
    lines.append(f"\n  TOP-5 PLACARES MAIS PROVÁVEIS")
    for rank, (hg, ag, prob) in enumerate(pred["top_scores"][:5], 1):
        if hg > ag:
            desc = f"({h})"
        elif hg == ag:
            desc = "(Empate)"
        else:
            desc = f"({a})"
        lines.append(f"  #{rank}  {hg}-{ag} {desc:<22}  → {prob:>5.1%}")

    # Mercados
    lines.append(f"\n  MERCADOS")
    lines.append(f"  Over 2.5:     {pred['over25']:>5.1%}  │  Under 2.5:  {pred['under25']:>5.1%}")
    lines.append(f"  Ambas marcam: {pred['btts']:>5.1%}  │  Não marcam: {pred['no_btts']:>5.1%}")

    # Seção de mercado (odds), se disponível
    if odds_entry is not None:
        from odds import format_odds_section
        lines.append(format_odds_section(h, a, ph, pd, pa, odds_entry))
    else:
        lines.append(sep)

    return "\n".join(lines)


# ------------------------------------------------------------------
# Cálculo de classificação de grupo
# ------------------------------------------------------------------

def calculate_standings(teams: List[str],
                         results: List[Tuple]) -> List[Dict]:
    """
    teams: 4 seleções do grupo
    results: list of (home, away, home_goals, away_goals)
    Retorna lista ordenada com stats de cada seleção.
    """
    stats = {t: {"pts": 0, "j": 0, "v": 0, "e": 0, "d": 0,
                 "gf": 0, "gc": 0, "sg": 0} for t in teams}

    for home, away, hg, ag in results:
        if home not in stats or away not in stats:
            continue
        stats[home]["j"]  += 1
        stats[away]["j"]  += 1
        stats[home]["gf"] += hg
        stats[home]["gc"] += ag
        stats[away]["gf"] += ag
        stats[away]["gc"] += hg
        stats[home]["sg"] += hg - ag
        stats[away]["sg"] += ag - hg

        if hg > ag:
            stats[home]["pts"] += 3
            stats[home]["v"]   += 1
            stats[away]["d"]   += 1
        elif hg == ag:
            stats[home]["pts"] += 1
            stats[away]["pts"] += 1
            stats[home]["e"]   += 1
            stats[away]["e"]   += 1
        else:
            stats[away]["pts"] += 3
            stats[away]["v"]   += 1
            stats[home]["d"]   += 1

    ordered = sorted(
        teams,
        key=lambda t: (-stats[t]["pts"], -stats[t]["sg"],
                       -stats[t]["gf"], t),
    )
    return [{"team": t, **stats[t]} for t in ordered]


# ------------------------------------------------------------------
# Amostragem de um placar a partir da matriz de probabilidade
# ------------------------------------------------------------------

def _sample_score(matrix: np.ndarray, rng: np.random.Generator) -> Tuple[int, int]:
    flat   = matrix.flatten()
    n      = len(flat)
    choice = rng.choice(n, p=flat)
    mg1    = matrix.shape[0]
    return divmod(choice, mg1)


# ------------------------------------------------------------------
# Monte Carlo – fase de grupos completa
# ------------------------------------------------------------------

def simulate_groups(model, schedule: List[Dict], groups: Dict[str, List[str]],
                    n_sims: int = 50_000,
                    seed: int = 42) -> Dict:
    """
    Simula a fase de grupos n_sims vezes.
    Retorna probabilidades de classificação para cada seleção.

    Critérios de avanço Copa 2026:
      - Top 2 de cada grupo = 24 seleções
      - 8 melhores 3.° lugares = 8 seleções
      Total: 32 seleções avançam
    """
    rng = np.random.default_rng(seed)

    # Pré-computar matrizes de probabilidade para jogos não disputados
    prob_matrices: Dict[Tuple, np.ndarray] = {}
    for m in schedule:
        if m["played"]:
            continue
        key = (m["home_team"], m["away_team"])
        if key not in prob_matrices:
            pred = model.predict(m["home_team"], m["away_team"], neutral=True)
            prob_matrices[key] = pred["matrix"]

    # Jogos já disputados
    played_results: Dict[Tuple, Tuple[int, int]] = {}
    for m in schedule:
        if m["played"] and m["home_score"] is not None:
            played_results[(m["home_team"], m["away_team"])] = (
                m["home_score"], m["away_score"]
            )

    # Contadores
    qualify_1st   = defaultdict(int)
    qualify_2nd   = defaultdict(int)
    qualify_3rd   = defaultdict(int)  # 3.° que avança
    eliminated    = defaultdict(int)
    total_pts     = defaultdict(float)

    print(f"Simulando {n_sims:,} cenários da fase de grupos...", end="", flush=True)

    for _ in range(n_sims):
        group_standings: List[Dict] = []  # standings de cada grupo nesta simulação

        for letter, teams in sorted(groups.items()):
            results_sim = []

            # Obter os 6 jogos deste grupo
            for m in schedule:
                ht, at = m["home_team"], m["away_team"]
                if ht not in teams or at not in teams:
                    continue
                key = (ht, at)
                if key in played_results:
                    hg, ag = played_results[key]
                else:
                    hg, ag = _sample_score(prob_matrices[key], rng)
                results_sim.append((ht, at, hg, ag))

            standings = calculate_standings(teams, results_sim)
            group_standings.append(standings)

            qualify_1st[standings[0]["team"]] += 1
            qualify_2nd[standings[1]["team"]] += 1

        # Determinar 8 melhores 3.° lugares
        thirds = [s[2] for s in group_standings]  # 3.° de cada grupo
        thirds_sorted = sorted(
            thirds,
            key=lambda x: (-x["pts"], -x["sg"], -x["gf"], x["team"])
        )
        for i, t in enumerate(thirds_sorted):
            if i < 8:
                qualify_3rd[t["team"]] += 1

    print(" OK")

    results = {}
    all_teams = [t for grp in groups.values() for t in grp]
    for team in all_teams:
        p1 = qualify_1st[team]  / n_sims
        p2 = qualify_2nd[team]  / n_sims
        p3 = qualify_3rd[team]  / n_sims
        results[team] = {
            "prob_1st":    p1,
            "prob_2nd":    p2,
            "prob_3rd_ok": p3,
            "prob_advance": p1 + p2 + p3,
            "prob_out":    1.0 - (p1 + p2 + p3),
        }

    return results


def format_group_simulation(results: Dict, groups: Dict[str, List[str]]) -> str:
    lines = []
    sep = "─" * 60
    lines.append(sep)
    lines.append("  SIMULAÇÃO DA FASE DE GRUPOS – COPA 2026 (50.000 cenários)")
    lines.append(sep)

    for letter, teams in sorted(groups.items()):
        lines.append(f"\n  GRUPO {letter}")
        lines.append(f"  {'Seleção':<26} {'Avança':>7}  {'1.°':>6}  {'2.°':>6}  {'3.°*':>6}")
        lines.append(f"  {'─'*26} {'─'*7}  {'─'*6}  {'─'*6}  {'─'*6}")
        group_results = sorted(
            [results[t] | {"team": t} for t in teams],
            key=lambda x: -x["prob_advance"]
        )
        for r in group_results:
            adv = r["prob_advance"]
            bar = _bar(adv, 12)
            lines.append(
                f"  {r['team']:<26} {adv:>6.1%}  "
                f"{r['prob_1st']:>5.1%}  {r['prob_2nd']:>5.1%}  {r['prob_3rd_ok']:>5.1%}"
            )

    lines.append(f"\n  * 3.° que avança como um dos 8 melhores terceiros colocados")
    lines.append(sep)
    return "\n".join(lines)


def format_current_standings(schedule: List[Dict],
                              groups: Dict[str, List[str]]) -> str:
    lines = []
    sep = "─" * 56
    lines.append(sep)
    lines.append("  CLASSIFICAÇÃO ATUAL – FASE DE GRUPOS")
    lines.append(sep)

    for letter, teams in sorted(groups.items()):
        results_real = []
        for m in schedule:
            if m["played"] and m["home_team"] in teams and m["away_team"] in teams:
                results_real.append((m["home_team"], m["away_team"],
                                     m["home_score"], m["away_score"]))

        standings = calculate_standings(teams, results_real)
        jogos_disputados = len(results_real)

        lines.append(f"\n  GRUPO {letter}  ({jogos_disputados}/6 jogos)")
        lines.append(f"  {'Pos':<3} {'Seleção':<26} {'J':>2} {'V':>2} {'E':>2} "
                     f"{'D':>2} {'GF':>3} {'GC':>3} {'SG':>3} {'Pts':>3}")
        lines.append(f"  {'─'*3} {'─'*26} {'─'*2} {'─'*2} {'─'*2} "
                     f"{'─'*2} {'─'*3} {'─'*3} {'─'*3} {'─'*3}")

        for pos, s in enumerate(standings, 1):
            marker = "→" if pos <= 2 else " "
            lines.append(
                f"  {marker}{pos:<2} {s['team']:<26} {s['j']:>2} {s['v']:>2} "
                f"{s['e']:>2} {s['d']:>2} {s['gf']:>3} {s['gc']:>3} "
                f"{s['sg']:>+3} {s['pts']:>3}"
            )

    lines.append(f"\n  → = classificado diretamente para as oitavas")
    lines.append(sep)
    return "\n".join(lines)
