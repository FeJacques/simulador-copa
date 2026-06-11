"""
Interface de linha de comando do Simulador Copa 2026.

Comandos:
  calibrar          – processa dados e calibra o modelo (executar 1x)
  prever            – previsão para qualquer partida
  inserir           – registrar resultado de um jogo da Copa 2026
  grupos            – classificação atual dos grupos
  simular           – simular fase de grupos (Monte Carlo)
  classificacao     – ranking de força de todas as seleções
"""
import argparse
import json
import os
import sys
import csv
import io

# Forçar UTF-8 no terminal Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Garantir que src/ está no path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import (
    load_matches, load_wc2026_schedule, detect_groups,
    normalize_team, _load_former_names
)
from odds import find_match_odds, save_odds_entry, implied_probs, BLEND_ALPHA
from dixon_coles import DixonColesModel
from simulator  import (
    format_prediction, format_current_standings,
    format_group_simulation, simulate_groups
)

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(BASE_DIR, "cache", "model.json")
WC2026_FILE = os.path.join(BASE_DIR, "wc2026_stats.json")
RESULTS_CSV = os.path.join(BASE_DIR, "results.csv")

CABECALHO = """
=================================================
  SIMULADOR ESTATÍSTICO COPA DO MUNDO 2026
  Modelo Dixon-Coles + Dados StatsBomb (xG)
=================================================
"""


# ------------------------------------------------------------------
# Utilitários
# ------------------------------------------------------------------

def _load_model(auto_calibrate: bool = True) -> DixonColesModel:
    if os.path.exists(MODEL_PATH):
        return DixonColesModel.load(MODEL_PATH)
    if auto_calibrate:
        print("Modelo não encontrado. Calibrando automaticamente...")
        return _do_calibrate()
    print("ERRO: modelo não calibrado. Execute:  python src/cli.py calibrar")
    sys.exit(1)


def _do_calibrate() -> DixonColesModel:
    matches = load_matches()
    if not matches:
        print("ERRO: nenhuma partida carregada.")
        sys.exit(1)
    print(f"Partidas carregadas: {len(matches)}")
    xg_count = sum(1 for m in matches if m["home_xg"] is not None)
    print(f"Partidas com dados xG (StatsBomb): {xg_count}")
    model = DixonColesModel()
    model.fit(matches, verbose=True)
    model.save(MODEL_PATH)
    print(f"Modelo salvo em {MODEL_PATH}")
    return model


def _resolve_team(name: str) -> str:
    """Normaliza e verifica se o nome de seleção é reconhecido."""
    former = _load_former_names()
    name   = normalize_team(name)
    return former.get(name, name)


def _update_results_csv(date: str, home_team: str, away_team: str,
                         home_score: int, away_score: int) -> bool:
    """Atualiza o placar no results.csv para o jogo especificado."""
    import tempfile, shutil

    updated = False
    tmp_path = RESULTS_CSV + ".tmp"

    with open(RESULTS_CSV, "r", encoding="utf-8", newline="") as infile, \
         open(tmp_path, "w", encoding="utf-8", newline="") as outfile:

        reader = csv.DictReader(infile)
        writer = csv.DictWriter(outfile, fieldnames=reader.fieldnames)
        writer.writeheader()

        for row in reader:
            if (row["date"] == date and
                    row["home_team"] == home_team and
                    row["away_team"] == away_team):
                row["home_score"] = str(home_score)
                row["away_score"] = str(away_score)
                updated = True
            writer.writerow(row)

    if updated:
        shutil.move(tmp_path, RESULTS_CSV)
    else:
        os.remove(tmp_path)

    return updated


def _save_wc2026_stats(entry: dict) -> None:
    """Adiciona ou atualiza estatísticas no arquivo wc2026_stats.json."""
    data = {"matches": []}
    if os.path.exists(WC2026_FILE):
        with open(WC2026_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

    key  = (entry["date"], entry["home_team"], entry["away_team"])
    data["matches"] = [
        m for m in data["matches"]
        if (m["date"], m["home_team"], m["away_team"]) != key
    ]
    data["matches"].append(entry)

    with open(WC2026_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ------------------------------------------------------------------
# Comandos
# ------------------------------------------------------------------

def cmd_calibrar(args):
    print(CABECALHO)
    _do_calibrate()
    print("\nConcluído. Use 'prever', 'grupos' ou 'simular' a seguir.")


def cmd_prever(args):
    print(CABECALHO)
    model   = _load_model()
    home    = _resolve_team(args.casa)
    away    = _resolve_team(args.fora)
    neutral = not args.nao_neutro

    try:
        pred = model.predict(home, away, neutral=neutral)
    except ValueError as e:
        print(f"ERRO: {e}")
        sys.exit(1)

    # Buscar xG histórico do StatsBomb se disponível
    xg_h = xg_a = None
    try:
        from data_loader import build_xg_cache
        xg_cache = build_xg_cache()
        # Calcular médias de xG das seleções nos dados StatsBomb
        home_xgs = [v["home_xg"] for v in xg_cache.values()
                    if v["home_team"] == home and v["home_xg"] is not None]
        away_xgs = [v["away_xg"] for v in xg_cache.values()
                    if v["away_team"] == away and v["away_xg"] is not None]
        xg_h_as_home = sum(home_xgs) / len(home_xgs) if home_xgs else None
        xg_a_as_away = sum(away_xgs) / len(away_xgs) if away_xgs else None
    except Exception:
        xg_h_as_home = xg_a_as_away = None

    odds_entry = find_match_odds(home, away)
    print(format_prediction(pred, xg_h_as_home, xg_a_as_away, odds_entry=odds_entry))

    # Parâmetros do modelo
    print(f"\n  PARÂMETROS DO MODELO")
    print(f"  {home:<26}  ATK {model.attack[home]:>+.3f}  DEF {model.defense[home]:>+.3f}")
    print(f"  {away:<26}  ATK {model.attack[away]:>+.3f}  DEF {model.defense[away]:>+.3f}")
    print(f"  Vantagem de jogar em casa: {model.home_advantage:>+.3f}")
    print(f"  (calibrado com {model.n_matches} partidas)")


def cmd_inserir(args):
    print(CABECALHO)

    home  = _resolve_team(args.casa)
    away  = _resolve_team(args.fora)
    date  = args.data
    hs    = args.gols_casa
    as_   = args.gols_fora

    # Verificar se o jogo está no calendário da Copa 2026
    schedule = load_wc2026_schedule()
    jogo = next(
        (m for m in schedule
         if m["date"] == date and m["home_team"] == home and m["away_team"] == away),
        None
    )

    if jogo is None:
        print(f"ERRO: Jogo não encontrado no calendário da Copa 2026:")
        print(f"  {date}  {home} vs {away}")
        print("\nJogos da Copa 2026 cadastrados:")
        for m in schedule[:10]:
            print(f"  {m['date']}  {m['home_team']} vs {m['away_team']}")
        print("  ...")
        sys.exit(1)

    # Atualizar results.csv
    # Tentar com os nomes originais do CSV
    found = _update_results_csv(date, args.casa, args.fora, hs, as_)
    if not found:
        found = _update_results_csv(date, home, away, hs, as_)

    # Salvar estatísticas extras
    entry = {
        "date":       date,
        "home_team":  home,
        "away_team":  away,
        "home_score": hs,
        "away_score": as_,
    }
    if args.xg_casa   is not None: entry["home_xg"]    = args.xg_casa
    if args.xg_fora   is not None: entry["away_xg"]    = args.xg_fora
    if args.chutes_casa is not None: entry["home_shots"] = args.chutes_casa
    if args.chutes_fora is not None: entry["away_shots"] = args.chutes_fora
    if args.posse_casa  is not None: entry["home_possession"] = args.posse_casa

    _save_wc2026_stats(entry)

    print(f"Resultado registrado:")
    print(f"  {date}  {home} {hs} x {as_} {away}")

    if args.xg_casa is not None:
        print(f"  xG: {home} {args.xg_casa:.2f}  |  {away} {args.xg_fora:.2f}")
    if args.chutes_casa is not None:
        print(f"  Chutes: {home} {args.chutes_casa}  |  {away} {args.chutes_fora}")
    if args.posse_casa is not None:
        print(f"  Posse: {home} {args.posse_casa:.0f}%  |  {away} {100-args.posse_casa:.0f}%")

    if not found:
        print("\nAVISO: linha no results.csv não foi atualizada (nomes podem divergir).")
        print("O resultado foi salvo em wc2026_stats.json e será usado na simulação.")

    print("\nRecalibrando modelo com o novo resultado...")
    _do_calibrate()
    print("Modelo atualizado.")


def cmd_grupos(args):
    print(CABECALHO)
    model    = _load_model()
    schedule = load_wc2026_schedule()
    groups   = detect_groups(schedule)
    print(format_current_standings(schedule, groups))


def cmd_simular(args):
    print(CABECALHO)
    model    = _load_model()
    schedule = load_wc2026_schedule()
    groups   = detect_groups(schedule)

    n_sims = getattr(args, "n", 50_000)
    results = simulate_groups(model, schedule, groups, n_sims=n_sims)
    print(format_group_simulation(results, groups))


def cmd_odds(args):
    from odds import load_odds
    print(CABECALHO)

    if args.acao == "listar":
        entries = load_odds()
        if not entries:
            print("Nenhuma odd cadastrada ainda.")
            print("Use:  copa.bat odds inserir <casa> <fora> <odd_h> <odd_d> <odd_a>")
            return
        print(f"  {'Partida':<40} {'1':>6} {'X':>6} {'2':>6}  {'Vig':>5}  {'Fonte'}")
        print(f"  {'─'*40} {'─'*6} {'─'*6} {'─'*6}  {'─'*5}  {'─'*12}")
        for e in entries:
            mkt = implied_probs(e["odds_h"], e["odds_d"], e["odds_a"])
            matchup = f"{e['home']} vs {e['away']}"
            src = e.get("source", "—")
            upd = e.get("updated", "")
            upd_str = f"  [{upd}]" if upd else ""
            print(f"  {matchup:<40} {e['odds_h']:>6.2f} {e['odds_d']:>6.2f} {e['odds_a']:>6.2f}"
                  f"  {mkt['vig_pct']:>4.1f}%  {src}{upd_str}")

    elif args.acao == "inserir":
        home  = _resolve_team(args.casa)
        away  = _resolve_team(args.fora)
        entry = {
            "home":    home,
            "away":    away,
            "odds_h":  args.odd_h,
            "odds_d":  args.odd_d,
            "odds_a":  args.odd_a,
            "source":  getattr(args, "fonte", "Bet365"),
            "updated": __import__("datetime").date.today().isoformat(),
        }
        mkt = implied_probs(args.odd_h, args.odd_d, args.odd_a)
        save_odds_entry(entry)
        print(f"Odds salvas: {home} vs {away}")
        print(f"  Odds: {args.odd_h:.2f} / {args.odd_d:.2f} / {args.odd_a:.2f}")
        print(f"  Probs implícitas (vig removida: {mkt['vig_pct']:.1f}%)")
        print(f"  {home} vence: {mkt['home']:.1%}  |  Empate: {mkt['draw']:.1%}"
              f"  |  {away} vence: {mkt['away']:.1%}")
        print(f"\nAgora 'copa.bat prever {args.casa} {args.fora}' mostrará a seção de mercado.")
    else:
        print(f"Ação desconhecida: {args.acao}")
        print("Use 'listar' ou 'inserir'.")


def cmd_classificacao(args):
    print(CABECALHO)
    model    = _load_model()
    schedule = load_wc2026_schedule()
    wc_teams = sorted({m["home_team"] for m in schedule} | {m["away_team"] for m in schedule})
    ratings  = model.team_ratings(filter_teams=wc_teams)

    print("─" * 62)
    print("  RANKING DE FORÇA – 48 SELEÇÕES DA COPA 2026")
    print("  (ATK = poder ofensivo | DEF = solidez defensiva | FORÇA = ATK+DEF)")
    print("─" * 62)
    print(f"  {'#':<3} {'Seleção':<28} {'ATK':>6}  {'DEF':>6}  {'FORÇA':>6}")
    print(f"  {'─'*3} {'─'*28} {'─'*6}  {'─'*6}  {'─'*6}")
    for i, r in enumerate(ratings, 1):
        print(f"  {i:<3} {r['team']:<28} {r['attack']:>+6.3f}  {r['defense']:>+6.3f}  {r['forca']:>+6.3f}")
    print("─" * 62)
    mu_str = f"μ={model.mu:.3f}, λ_avg={float(__import__('math').exp(model.mu)):.2f} gols/time/jogo"
    print(f"  (Calibrado com {model.n_matches} partidas | {mu_str})\n")


# ------------------------------------------------------------------
# Parser principal
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        prog="simulador",
        description="Simulador Estatístico Copa do Mundo FIFA 2026",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python src/cli.py calibrar
  python src/cli.py prever Brasil Marrocos
  python src/cli.py prever "South Korea" "Czech Republic"
  python src/cli.py inserir 2026-06-13 Brasil Marrocos 2 1 --xg-casa 1.8 --xg-fora 0.9 --chutes-casa 12 --chutes-fora 6 --posse-casa 58
  python src/cli.py grupos
  python src/cli.py simular
  python src/cli.py classificacao
        """
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    # calibrar
    sub.add_parser("calibrar", help="Calibrar o modelo com dados históricos")

    # prever
    p_prev = sub.add_parser("prever", help="Previsão para uma partida")
    p_prev.add_argument("casa", metavar="SELEÇÃO_CASA",
                        help='Seleção mandante  ex: "Brasil"')
    p_prev.add_argument("fora", metavar="SELEÇÃO_FORA",
                        help='Seleção visitante ex: "Marrocos"')
    p_prev.add_argument("--nao-neutro", action="store_true",
                        help="Usar vantagem de jogar em casa (não-neutro)")

    # inserir
    p_ins = sub.add_parser("inserir",
                            help="Registrar resultado de jogo da Copa 2026")
    p_ins.add_argument("data",      metavar="DATA",        help="AAAA-MM-DD")
    p_ins.add_argument("casa",      metavar="SELEÇÃO_CASA")
    p_ins.add_argument("fora",      metavar="SELEÇÃO_FORA")
    p_ins.add_argument("gols_casa", metavar="GOLS_CASA",  type=int)
    p_ins.add_argument("gols_fora", metavar="GOLS_FORA",  type=int)
    p_ins.add_argument("--xg-casa",      type=float, default=None,
                       help="xG da seleção da casa")
    p_ins.add_argument("--xg-fora",      type=float, default=None,
                       help="xG da seleção visitante")
    p_ins.add_argument("--chutes-casa",  type=int,   default=None,
                       help="Total de chutes da casa")
    p_ins.add_argument("--chutes-fora",  type=int,   default=None,
                       help="Total de chutes do visitante")
    p_ins.add_argument("--posse-casa",   type=float, default=None,
                       help="Posse de bola da casa (percentual, ex: 58)")

    # grupos
    sub.add_parser("grupos", help="Classificação atual dos grupos")

    # simular
    p_sim = sub.add_parser("simular", help="Simular fase de grupos (Monte Carlo)")
    p_sim.add_argument("--n", type=int, default=50_000,
                       help="Número de simulações (padrão: 50000)")

    # classificacao
    sub.add_parser("classificacao", help="Ranking de força de todas as seleções")

    # odds
    p_odds = sub.add_parser("odds", help="Gerenciar odds de mercado (prior de calibração)")
    odds_sub = p_odds.add_subparsers(dest="acao", required=True)

    odds_sub.add_parser("listar", help="Listar todas as odds cadastradas")

    p_oi = odds_sub.add_parser("inserir", help="Inserir/atualizar odds de uma partida")
    p_oi.add_argument("casa",  metavar="SELEÇÃO_CASA")
    p_oi.add_argument("fora",  metavar="SELEÇÃO_FORA")
    p_oi.add_argument("odd_h", metavar="ODD_CASA",   type=float,
                      help="Odd decimal para vitória da casa  ex: 1.90")
    p_oi.add_argument("odd_d", metavar="ODD_EMPATE", type=float,
                      help="Odd decimal para empate  ex: 3.40")
    p_oi.add_argument("odd_a", metavar="ODD_FORA",   type=float,
                      help="Odd decimal para vitória do visitante  ex: 4.20")
    p_oi.add_argument("--fonte", default="Bet365",
                      help="Fonte das odds (padrão: Bet365)")

    args = parser.parse_args()

    dispatch = {
        "calibrar":      cmd_calibrar,
        "prever":        cmd_prever,
        "inserir":       cmd_inserir,
        "grupos":        cmd_grupos,
        "simular":       cmd_simular,
        "classificacao": cmd_classificacao,
        "odds":          cmd_odds,
    }
    dispatch[args.comando](args)


if __name__ == "__main__":
    main()
