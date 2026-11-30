# Previsão de Carga Elétrica e Gestão pelo Lado da Demanda (Smart Grid)

Projeto de aprendizado de máquina aplicado à previsão de demanda de energia elétrica de curto prazo, desenvolvido no contexto de estudos em Engenharia Elétrica e Ciência de Dados (IFMA).

## Objetivo
Prever o consumo elétrico horário com base em histórico temporal e variáveis operacionais, permitindo identificar picos de demanda e apoiar estratégias de *Demand Side Management* (DSM).

## Estrutura do Projeto
```text
smart-grid-load-forecasting/
├── data/
│   └── sample_load_data.csv      # Amostra estruturada de série temporal de carga
├── src/
│   ├── generate_dataset.py       # Gerador de dataset sintético compatível com séries de carga
│   └── train_forecasting.py      # Pipeline completo de pré-processamento, treino e avaliação
├── requirements.txt
└── README.md
```

## Tecnologias Utilizadas
- **Linguagem:** Python 3.10+
- **Manipulação de Dados:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (`RandomForestRegressor`, `GradientBoostingRegressor`, `TimeSeriesSplit`)
- **Métricas:** MAE (Erro Absoluto Médio), RMSE (Raiz do Erro Quadrático Médio) e $R^2$

## Como Executar
1. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
2. Gere a amostra de dados (opcional, caso não utilize um dataset externo):
   ```bash
   python src/generate_dataset.py
   ```
3. Execute o pipeline de treinamento e avaliação:
   ```bash
   python src/train_forecasting.py
   ```

## Autor
**Samuel Praga Sampaio** — Graduando em Engenharia Elétrica (IFMA)
