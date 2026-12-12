# Karachi House Price Estimator

A Streamlit app for historical asking-price estimates with House / Apartment selection,
price ranges, and property-type-specific locality benchmarks.

## Estimator modes

The default **General residential** mode restores all 72 original locality categories.
It uses the original 2023 model, combining residential property types without claiming
house/apartment-specific predictions. General model test MAE is PKR 8,164,107; interval
coverage is 82.19%. Its metadata is in models/model_meta.json.

The optional **House / Apartment** mode uses the separate labelled dataset covering nine
localities. Its own estimates, locality medians, data source and evaluation metrics are
shown when selected. Switching modes clears the previous result. The model statistics
below describe this optional typed model, not the general model.


## Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub.
2. Create an app from Shahzebsoomro1/karachi-house-price.
3. Select branch main and entrypoint app.py.
4. In Advanced settings, select Python 3.14, matching the verified local environment.
5. Deploy. No API keys or secrets are required.

This repository contains the runtime files and saved models. Training is not run at startup.
The cloud build must succeed before a public live URL can be claimed.

## Run locally

```sh
python -m venv .venv
# Activate the virtual environment for your operating system.
pip install -r requirements.txt
streamlit run app.py
```

## Model and data

The model uses Faiq Ali's [Karachi, Pakistan Property Prices 2023 dataset](https://www.kaggle.com/datasets/faiqali1/karachi-pakistan-property-prices-2023).
Flat labels are presented as Apartment. The cleaned subset contains 3,842 listings:
3,073 training and 769 held-out test records. Raw listings are not included.

Coverage: Bahria Town Karachi, Clifton, and DHA phases 1, 2, 4, 5, 6, 7 and 8.
These are 2023 asking prices, not current valuations or completed sale prices.
Advertised areas do not consistently distinguish plot size from covered area.

Gradient Boosting was selected over a median baseline by five-fold training CV MAE.
Test MAE: PKR 11,450,775; test R2: 0.8867. Measured prediction-range coverage: 81.92%
(target 80%). Calibration uses out-of-fold training predictions. Full current model
metadata and per-type errors are in models/typed/model_meta.json.

The app is an educational project, not financial advice. Dataset license terms were
not verified; no open-license claim is made. Original data remains with its publisher.

## Files

- app.py: interface, locality explorer and model information.
- src/: inference, preprocessing transformer definitions and paths needed to load models.
- models/typed/: saved point/range models and training-only locality statistics.
- requirements.txt: runtime versions matching the saved models.
- .streamlit/config.toml: theme and app settings.
