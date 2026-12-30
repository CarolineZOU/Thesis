# Undergraduate research, 2024–2026

Papers and code from my bachelor's degree in International Economics and Trade at Jiangnan University. Three of the five projects were done in teams. I removed co-authors' and advisors' names and contact details from the posted copies.

| Project | Year | Context | Methods | Files |
|---|---|---|---|---|
| [Air-quality forecasting for three cities (HO-STGCN)](stgcn-air-quality/) | 2025 | National Statistical Modeling Competition, undergraduate first prize in Jiangsu (team) | Spatio-temporal graph convolution, PSO / WOA / GA hyperparameter search | Paper (EN, CN), Python code, data |
| [Service-trade pilot policy and export sophistication](undergraduate-thesis/) | 2026 | Undergraduate thesis | Staggered DID with propensity-score matching | Summary |
| [Demonstration bases and firms' digital transformation](psm-did-digital-transformation/) | 2025 | Course paper | PSM-DID, event study, placebo test, mechanism tests | Paper (CN), Stata code and output |
| [Momentum in tennis: Wimbledon 2023](mcm-2024-wimbledon-momentum/) | 2024 | MCM Problem C, Honorable Mention (team) | Bayesian optimization, hypothesis tests, random forest | Paper (EN) |
| [Digital-services trade along the Belt and Road](digital-services-trade-bri/) | 2024 | National Business Elite Challenge, International Trade (team) | Stochastic frontier gravity model, mediation analysis | Paper (CN) |

I later rebuilt the air-quality project with a split by year, simple baselines and unit tests. That version is in [pm25-forecast](https://github.com/CarolineZOU/pm25-forecast). I also redid the tennis project, this time taking the serve into account, in [wimbledon-momentum](https://github.com/CarolineZOU/wimbledon-momentum).

## Air-quality forecasting for three cities (HO-STGCN)

Daily AQI and PM2.5 forecasts for Beijing, Tianjin and Shijiazhuang. The cities are nodes in a graph, with edge weights based on distance and relative GDP. Graph convolutions pass information between cities, and a 1-D convolution handles the time series. We searched the hyperparameters with particle swarm optimization (PSO), the whale optimization algorithm (WOA), a genetic algorithm (GA) and a PSO–WOA hybrid.

- `paper_EN.pdf`, `paper_CN.pdf`: the competition paper in English and Chinese.
- `data/jingjinji.xlsx`: daily pollutants (AQI, PM2.5, PM10, SO2, NO2, CO, O3) and weather (temperature, pressure, humidity, wind speed, dew point, precipitation) for the three cities, 2017-01-01 to 2023-12-31.
- `code/gcn_ga.py`, `code/gcn_woa.py`: graph-convolution model for AQI, tuned with GA or WOA.
- `code/stgcn_ga.py`, `code/stgcn_pso.py`, `code/stgcn_woa.py`: spatio-temporal model for AQI, one script per optimizer.
- `code/stgcn_pso_woa.py`: the PSO–WOA hybrid for PM2.5, with heatmaps of the learned weights between cities.

```bash
cd stgcn-air-quality
pip install -r requirements.txt
python code/stgcn_pso_woa.py
```

Run the scripts from `stgcn-air-quality/`, since they read `data/jingjinji.xlsx` by relative path. Each one writes to its own output folder. Plot labels are in Chinese and need the SimHei font.

## Service-trade pilot policy and export sophistication (thesis)

China rolled out its service-trade innovation pilot to cities in stages. I used that timing to estimate how the policy changed the technological sophistication of listed firms' exports. A one-page [summary](undergraduate-thesis/abstract.md) is posted here, not the full text.

## Demonstration bases and firms' digital transformation

Did firms become more digital after their city was named a national entrepreneurship and innovation demonstration base? Using 4,401 Shanghai and Shenzhen A-share firms from 2012 to 2023, the paper finds that they did, most clearly in eastern China.

- `paper_CN.pdf`: the paper, in Chinese.
- `analysis.do`: Stata code for the baseline two-way fixed-effects DID, event study, placebo test (500 draws), other robustness checks, heterogeneity by region and factor intensity, and mechanism tests (R&D spending, patents, digital financial inclusion). The matching step is not in this file.
- `stata_output.pdf`: the code with its regression output.

The firm data come from commercial databases, so I can't share them here.

## Momentum in tennis: Wimbledon 2023

Our entry for MCM 2024 Problem C. We built a point-by-point momentum index, with weights set by Bayesian optimization, and tested whether swings in a match look random. A random forest then predicts when momentum will shift. We also tried the model on women's singles matches.

The paper concludes that momentum is not random, but its simulations ignore who is serving. When I [redid the test](https://github.com/CarolineZOU/wimbledon-momentum) with the serve included, I found no clear evidence of momentum.

## Digital-services trade along the Belt and Road

A stochastic frontier gravity model of trade between 36 Belt and Road countries, 2013–2021. Countries with a more developed digital economy had more potential to export digital services. Part of that link runs through the share of services in GDP and through a digital-technology index.
