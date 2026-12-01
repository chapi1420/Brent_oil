# Brent Oil Price Analysis

How do wars, crises and OPEC decisions move the price of oil? This project analyses 35 years of daily Brent crude prices, detects the moments where the market's behaviour changed, and builds forecasting models (ARIMA and LSTM).

![Tests](https://github.com/chapi1420/Brent_oil/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)

![Brent oil price with detected change points](images/change_points.png)

## Key findings

- **Data:** 9,011 daily prices from 20 May 1987 to 14 November 2022.
- **Range:** from a low of **$9.10** (10 December 1998) to a high of **$143.95** (3 July 2008).
- **16 change points** were detected with the PELT algorithm. They cluster around the big shocks:
  - **2008:** the run-up to the financial crisis and the crash that followed (March and October 2008)
  - **2014–2015:** the oversupply price collapse (September 2014 to August 2015)
  - **2020:** the COVID-19 crash and recovery (March and May 2020)
  - **2022:** the price surge at the start of 2022
- **Volatility** (30-day rolling standard deviation) peaks at the end of 2008 and in spring 2020, and rises again in 2022.

![30-day rolling volatility of Brent oil prices](images/volatility.png)

## The scenario

This was a 10 Academy challenge: as a data scientist at *Birhan Energies*, a consultancy for the energy sector, find out how political and economic events affect Brent oil prices, so investors and policymakers can make better decisions.

## What's inside

| Path | What it does |
|---|---|
| [scripts/preprocess.py](scripts/preprocess.py) | Loads the raw prices, parses dates, removes missing values and duplicate rows |
| [scripts/eda.py](scripts/eda.py) | Trend, volatility, distribution, seasonal heatmap and change point detection (`ruptures`) |
| [scripts/feature_engineering.py](scripts/feature_engineering.py) | Lag features, moving averages and volatility features for modelling |
| [scripts/arima.py](scripts/arima.py), [scripts/lstm.py](scripts/lstm.py) | ARIMA(5,1,0) and LSTM forecasting models |
| [scripts/evaluation.py](scripts/evaluation.py) | Trains and compares both models |
| [app/app.py](app/app.py) | Flask API that serves predictions from the trained model |
| [notebooks/](notebooks/) | The preprocessing and EDA walkthrough |
| [tests/](tests/) | Unit tests for preprocessing, EDA and feature engineering |

## Run it

```bash
git clone https://github.com/chapi1420/Brent_oil.git
cd Brent_oil
pip install -r requirements.txt

# The raw price file is kept in the DVC cache in this repo
mkdir -p Data
cp .dvc/cache/files/md5/d0/c04389f4342834f8bf82d05f08bdb4 Data/BrentOilPrices.csv

python scripts/preprocess.py   # writes Data/cleaned_BrentOilPrices.csv
python scripts/eda.py          # charts
pytest tests                   # unit tests
```

## A bug worth knowing about

An earlier version of the preprocessing removed "duplicates" by comparing **prices only**, after the date had become the index. Any two days with the same price counted as duplicates, so **3,996 of the 9,011 days (44%) were deleted** before the analysis. Duplicates are now checked on date and price together, and a test makes sure that two days with the same price are both kept. The charts and numbers above come from the corrected pipeline.

## Tech

Python · pandas · NumPy · Matplotlib · seaborn · ruptures · scikit-learn · statsmodels · TensorFlow/Keras · Flask · DVC · pytest · GitHub Actions

## Author

Nahom Temesgen Nadew · [GitHub](https://github.com/chapi1420) · [LinkedIn](https://www.linkedin.com/in/nahom-temesgen-nadew-8b504534b)
