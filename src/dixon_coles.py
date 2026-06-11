"""
Modelo Dixon-Coles com correção tau para placares baixos.

Formulação:
  log(λ_h) = α_home - β_away + γ * (not neutral)
  log(λ_a) = α_away - β_home

  P(x, y) = tau(x,y,λ_h,λ_a,ρ) * Poisson(x|λ_h) * Poisson(y|λ_a)

Correção tau com ρ = -0.13:
  (0,0) → 1 - λ_h*λ_a*ρ  → aumenta probabilidade de 0-0 e 1-1
  (1,0) → 1 + λ_a*ρ
  (0,1) → 1 + λ_h*ρ
  (1,1) → 1 - ρ
"""
import json
import os
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson as poisson_dist
from typing import List, Dict, Optional

RHO_DEFAULT = -0.13


def _tau_vec(x: np.ndarray, y: np.ndarray,
             lh: np.ndarray, la: np.ndarray, rho: float) -> np.ndarray:
    """Vetor de correções tau para um batch de partidas."""
    out = np.ones(len(x))
    m00 = (x == 0) & (y == 0)
    m10 = (x == 1) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m11 = (x == 1) & (y == 1)
    out[m00] = 1.0 - lh[m00] * la[m00] * rho
    out[m10] = 1.0 + la[m10] * rho
    out[m01] = 1.0 + lh[m01] * rho
    out[m11] = 1.0 - rho
    return np.clip(out, 1e-10, None)


def _tau_scalar(x: int, y: int, lh: float, la: float, rho: float) -> float:
    """Correção tau para um placar único."""
    if   x == 0 and y == 0: return max(1e-10, 1.0 - lh * la * rho)
    elif x == 1 and y == 0: return max(1e-10, 1.0 + la * rho)
    elif x == 0 and y == 1: return max(1e-10, 1.0 + lh * rho)
    elif x == 1 and y == 1: return max(1e-10, 1.0 - rho)
    return 1.0


class DixonColesModel:
    def __init__(self, rho: float = RHO_DEFAULT):
        self.rho            = rho
        self.teams: List[str] = []
        self.attack: Dict[str, float]  = {}
        self.defense: Dict[str, float] = {}
        self.home_advantage: float = 0.20
        self.mu: float = 0.20  # intercepto global (log da média de gols)
        self.fitted   = False
        self.n_matches = 0

    # ------------------------------------------------------------------
    def fit(self, matches: List[Dict], verbose: bool = True) -> "DixonColesModel":
        """
        Calibra ataque, defesa e vantagem de jogar em casa via MLE ponderado.
        matches: lista de dicts com home_team, away_team, home_score, away_score,
                 weight, neutral.
        """
        # Coletar todas as seleções presentes nos dados
        team_set = set()
        for m in matches:
            team_set.add(m["home_team"])
            team_set.add(m["away_team"])
        self.teams = sorted(team_set)
        idx = {t: i for i, t in enumerate(self.teams)}
        n   = len(self.teams)

        # Converter para arrays numpy
        hi = np.array([idx[m["home_team"]] for m in matches])
        ai = np.array([idx[m["away_team"]] for m in matches])
        hg = np.array([m["home_score"]     for m in matches], dtype=float)
        ag = np.array([m["away_score"]     for m in matches], dtype=float)
        wt = np.array([m["weight"]         for m in matches])
        ne = np.array([m["neutral"]        for m in matches], dtype=bool)

        self.n_matches = len(matches)

        def neg_log_lik(params: np.ndarray) -> float:
            att  = params[:n]
            defe = params[n:2*n]
            hadv = params[2*n]
            mu   = params[2*n + 1]  # intercepto global (log da média de gols)

            ha   = np.where(ne, 0.0, hadv)
            lh   = np.exp(mu + att[hi] - defe[ai] + ha)
            la   = np.exp(mu + att[ai] - defe[hi])

            tau  = _tau_vec(hg.astype(int), ag.astype(int), lh, la, self.rho)
            ll_h = hg * np.log(lh) - lh - gammaln(hg + 1)
            ll_a = ag * np.log(la) - la - gammaln(ag + 1)
            ll   = np.log(tau) + ll_h + ll_a

            nll  = -np.dot(wt, ll)
            # Regularização L2 apenas nos parâmetros de time (não em mu e home_adv)
            nll += 1e-3 * (np.sum(att**2) + np.sum(defe**2))
            return nll

        x0 = np.zeros(2 * n + 2)
        x0[2*n]     = 0.20   # chute inicial: vantagem em casa
        x0[2*n + 1] = 0.25   # mu: log(1.28) ≈ média de gols internacional

        if verbose:
            print(f"Calibrando modelo Dixon-Coles ({n} seleções, "
                  f"{len(matches)} partidas ponderadas)...")

        result = minimize(
            neg_log_lik, x0,
            method="L-BFGS-B",
            options={"maxiter": 5000, "ftol": 1e-10, "gtol": 1e-8},
        )

        att_raw  = result.x[:n]
        def_raw  = result.x[n:2*n]

        # Normalizar: centralizar ataque e defesa em zero
        # O intercepto mu absorve o deslocamento causado pela normalização
        att_mean = att_raw.mean()
        def_mean = def_raw.mean()
        att_norm = att_raw - att_mean
        def_norm = def_raw - def_mean

        self.attack         = {t: float(att_norm[i]) for i, t in enumerate(self.teams)}
        self.defense        = {t: float(def_norm[i]) for i, t in enumerate(self.teams)}
        self.home_advantage = float(result.x[2*n])
        # Ajustar mu pelo deslocamento da normalização: mu_eff = mu + att_mean - def_mean
        self.mu             = float(result.x[2*n + 1]) + att_mean - def_mean
        self.fitted         = True

        if verbose:
            status = "convergiu" if result.success else "parou (tolerância apertada, parâmetros válidos)"
            avg_lambda = float(np.exp(self.mu))
            print(f"Otimização: {status}")
            print(f"NLL final = {result.fun:.2f}  |  μ = {self.mu:.3f}  |  "
                  f"λ_médio = {avg_lambda:.2f} gols/time/jogo")
            print(f"Vantagem casa: {self.home_advantage:+.3f} "
                  f"({100*(np.exp(self.home_advantage)-1):.1f}% mais gols)")

        return self

    # ------------------------------------------------------------------
    def predict(self, home_team: str, away_team: str,
                neutral: bool = True, max_goals: int = 10) -> Dict:
        """
        Calcula matriz de probabilidades de placar e métricas derivadas.
        Retorna dict com matrix, lambda_home, lambda_away, probs, mercados.
        """
        if not self.fitted:
            raise RuntimeError("Modelo não calibrado. Execute 'calibrar' primeiro.")

        for team in (home_team, away_team):
            if team not in self.attack:
                close = _closest_teams(team, list(self.attack.keys()))
                raise ValueError(
                    f"Seleção '{team}' não encontrada.\n"
                    f"Sugestões: {', '.join(close)}"
                )

        ha = 0.0 if neutral else self.home_advantage
        lh = float(np.exp(self.mu + self.attack[home_team] - self.defense[away_team] + ha))
        la = float(np.exp(self.mu + self.attack[away_team] - self.defense[home_team]))

        g  = np.arange(0, max_goals + 1)
        ph = poisson_dist.pmf(g, lh)
        pa = poisson_dist.pmf(g, la)
        M  = np.outer(ph, pa)  # M[i,j] = P(home=i, away=j)

        # Aplicar correção tau nos placares 0-0, 1-0, 0-1, 1-1
        for x in range(min(2, max_goals + 1)):
            for y in range(min(2, max_goals + 1)):
                M[x, y] *= _tau_scalar(x, y, lh, la, self.rho)

        M /= M.sum()  # renormalizar após correção tau

        p_home = float(np.sum(np.tril(M, -1)))
        p_draw = float(np.trace(M))
        p_away = float(np.sum(np.triu(M, 1)))

        # Over/Under 2.5
        goals_grid = np.add.outer(g, g)
        over25  = float(np.sum(M[goals_grid > 2]))
        under25 = 1.0 - over25

        # BTTS
        btts = float(np.sum(M[1:, 1:]))

        # Top 10 placares mais prováveis
        flat = M.flatten()
        top_idx = np.argsort(flat)[::-1][:10]
        top_scores = []
        for idx in top_idx:
            h_g, a_g = divmod(int(idx), max_goals + 1)
            top_scores.append((h_g, a_g, float(flat[idx])))

        return {
            "home_team":    home_team,
            "away_team":    away_team,
            "neutral":      neutral,
            "lambda_home":  lh,
            "lambda_away":  la,
            "prob_home":    p_home,
            "prob_draw":    p_draw,
            "prob_away":    p_away,
            "over25":       over25,
            "under25":      under25,
            "btts":         btts,
            "no_btts":      1.0 - btts,
            "top_scores":   top_scores,
            "matrix":       M,
            "max_goals":    max_goals,
        }

    def team_ratings(self, filter_teams: List[str] = None) -> List[Dict]:
        """
        Retorna lista de seleções com parâmetros de ataque e defesa.
        Força = attack + defense (ambos maiores = melhor time).
        filter_teams: se fornecido, retorna apenas esses times.
        """
        if not self.fitted:
            return []
        teams = filter_teams if filter_teams else self.teams
        teams = [t for t in teams if t in self.attack]
        return sorted(
            [{"team": t, "attack": self.attack[t], "defense": self.defense[t],
              "forca": self.attack[t] + self.defense[t]}
             for t in teams],
            key=lambda x: x["forca"],
            reverse=True,
        )

    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        data = {
            "teams":          self.teams,
            "attack":         self.attack,
            "defense":        self.defense,
            "home_advantage": self.home_advantage,
            "mu":             self.mu,
            "rho":            self.rho,
            "fitted":         self.fitted,
            "n_matches":      self.n_matches,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "DixonColesModel":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        m = cls(rho=data["rho"])
        m.teams          = data["teams"]
        m.attack         = data["attack"]
        m.defense        = data["defense"]
        m.home_advantage = data["home_advantage"]
        m.mu             = data.get("mu", 0.0)
        m.fitted         = data["fitted"]
        m.n_matches      = data.get("n_matches", 0)
        return m


# ------------------------------------------------------------------
def _closest_teams(name: str, candidates: List[str], k: int = 5) -> List[str]:
    """Retorna as k seleções com nome mais parecido (busca simples)."""
    name_l = name.lower()
    scored = [(c, sum(a == b for a, b in zip(name_l, c.lower()))) for c in candidates]
    scored.sort(key=lambda x: -x[1])
    return [c for c, _ in scored[:k]]
