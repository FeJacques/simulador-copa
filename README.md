# Simulador Copa do Mundo 2026

Simulador estatístico da Copa do Mundo 2026 baseado no modelo **Dixon-Coles**, calibrado com odds de mercado como prior.

## Como usar

```bash
# Instalar dependências
pip install -r requirements.txt

# Rodar o menu interativo
menu.bat
```

## Estrutura

```
src/
  dixon_coles.py   # Modelo estatístico de previsão de placares
  simulator.py     # Simulação dos jogos e torneio
  data_loader.py   # Carregamento de dados históricos
  weights.py       # Pesos temporais para calibração
  cli.py           # Interface de linha de comando
  menu.py          # Menu interativo
```

## Dados

- `results.csv` — resultados históricos de seleções
- `goalscorers.csv` — artilheiros históricos
- `shootouts.csv` — histórico de pênaltis
- `open-data-master/` — dados StatsBomb

## Modelo

O simulador usa o modelo Dixon-Coles (1997) com:
- Correção para placares baixos (0×0, 1×0, 0×1, 1×1)
- Decaimento temporal via pesos exponenciais
- Calibração com odds de mercado como prior bayesiano
