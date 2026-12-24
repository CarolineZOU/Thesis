# Undergraduate Research, 2024–2026

Papers and code from my undergraduate studies in International Economics and Trade at Jiangnan University. Three of the five projects were team efforts; the posted copies leave out co-authors' and advisors' names and contact details.

| Project | Year | Context | Methods | In this folder |
|---|---|---|---|---|
| [Multi-city air-quality forecasting (HO-STGCN)](stgcn-air-quality/) | 2025 | National Statistical Modeling Competition, Jiangsu division: undergraduate first prize (team) | Spatio-temporal graph convolution, PSO / WOA / GA hyperparameter search | Paper (EN, CN), Python code, data |
| [Service-trade pilot policy and export sophistication](undergraduate-thesis/) | 2026 | Undergraduate thesis | Staggered DID with propensity-score matching, A-share firms 2012–2023 | Abstract |
| [Demonstration bases and firms' digital transformation](psm-did-digital-transformation/) | 2025 | Course paper | PSM-DID, event study, 500-draw placebo test, mechanism tests | Paper (CN), Stata code and output |
| [Momentum in tennis: Wimbledon 2023](mcm-2024-wimbledon-momentum/) | 2024 | MCM Problem C: Honorable Mention (team) | Bayesian-optimized momentum index, hypothesis tests, random forest | Paper (EN) |
| [Digital economy and digital-services trade along the Belt and Road](digital-services-trade-bri/) | 2024 | National Business Elite Challenge, International Trade (team) | Stochastic frontier gravity model, mediation analysis | Paper (CN) |

A reproducible rebuild of the air-quality forecasting problem, with a chronological train / validation / test split, simple baselines and unit tests, is in [pm25-forecast](https://github.com/CarolineZOU/pm25-forecast).

## Multi-city air-quality forecasting (HO-STGCN)

Daily forecasts of AQI and PM2.5 for Beijing, Tianjin and Shijiazhuang. The three cities form a graph whose edge weights mix inverse distance and relative GDP; graph convolutions carry information between cities and a 1-D temporal convolution handles the time series. Hyperparameters are searched with particle swarm optimization (PSO), the whale optimization algorithm (WOA), a genetic algorithm (GA), and a PSO–WOA hybrid.

- `paper_EN.pdf`, `paper_CN.pdf`: English and Chinese versions of the competition paper.
- `data/jingjinji.xlsx`: daily pollutant concentrations (AQI, PM2.5, PM10, SO2, NO2, CO, O3) and weather (temperature, pressure, humidity, wind speed, dew point, precipitation) for the three cities, 2017-01-01 to 2023-12-31.
- `code/gcn_ga.py`, `code/gcn_woa.py`: graph-convolution AQI model tuned with GA or WOA.
- `code/stgcn_ga.py`, `code/stgcn_pso.py`, `code/stgcn_woa.py`: spatio-temporal model for AQI with each optimizer.
- `code/stgcn_pso_woa.py`: the PSO–WOA hybrid for PM2.5, with heatmaps of learned cross-city transport weights.

```bash
cd stgcn-air-quality
pip install -r requirements.txt
python code/stgcn_pso_woa.py
```

Each script reads `data/jingjinji.xlsx` relative to the working directory and writes results to its own output folder. Plot labels are in Chinese and use the SimHei font.

## Service-trade pilot policy and export sophistication (thesis)

Treats the staged roll-out of China's service-trade innovation pilot cities as a quasi-natural experiment and estimates its effect on listed firms' export technological sophistication with a multi-period DID combined with propensity-score matching. Heterogeneity is examined by region, ownership and audit quality; mechanisms are capital deepening, digital transformation and total factor productivity. Only the [abstract](undergraduate-thesis/abstract.md) is posted.

## Demonstration bases and firms' digital transformation

Panel of 4,401 Shanghai and Shenzhen A-share firms, 2012–2023. Estimates how the designation of national mass-entrepreneurship and innovation demonstration bases affects the digital transformation of firms in the host city.

- `paper_CN.pdf`: the paper (Chinese).
- `analysis.do`: Stata code for the baseline two-way fixed-effects DID, event study, 500-draw placebo test, winsorizing, sample and window changes, a concurrent-policy control, heterogeneity by region and factor intensity, and mechanism tests (R&D spending, patents, digital financial inclusion). The matching step is not in this file.
- `stata_output.pdf`: code and regression output as run.

The firm-level data come from commercial databases and are not included.

## Momentum in tennis: Wimbledon 2023

MCM 2024 Problem C. Builds a point-by-point momentum index whose factor weights are set by Bayesian optimization, tests whether swings in play are random with hypothesis tests and simulation, predicts momentum shifts with a random forest, and checks how well the model carries over to other matches.

## Digital economy and digital-services trade along the Belt and Road

Uses a stochastic frontier gravity model for 36 Belt and Road countries to estimate bilateral trade efficiency and export potential in digital services, and finds that an exporter's digital-economy development raises that potential, partly through the services share of GDP and a digital-technology index.
