# Cricket Win Probability & What-If Simulator

A chase win-probability service and scenario sandbox built for T20/IPL broadcast and fantasy analytics workflows.
## Notes
- Live Demo: [IPL Chase Win Predictor on Streamlit Cloud](https://cricket-win-simulator-ctqzzdkbzoybxrebpnmjji.streamlit.app/)
- Streamlit serves automatically from local `artifacts/` fallback when the FastAPI backend is offline.
- Raw IPL CSVs stay local under `data/raw/` (ignored via `.gitignore`).

## Framing (AI -> Industry -> Business Value)
- **AI:** Chase probability models benchmarked on a temporal holdout (`<=2024` train: 1,076 matches, `2025-2026` test: 142 matches / 16,306 balls) with smoothed venue priors and What-If Monte Carlo ranges.
- **Industry:** Sports broadcasting, second-screen apps, and fantasy cricket tooling.
- **Business Value:** Turns raw chase numbers into leverage shifts and bounded What-If ranges so producers and analysts can spot turning points quickly.

## Temporal Holdout Results (2025-2026 unseen matches)
| Model | Log-Loss | Brier Score | ROC-AUC |
| :--- | :---: | :---: | :---: |
| Logistic Regression (Selected) | 0.4159 | 0.1346 | 0.9070 |
| Calibrated GBDT (`HistGradientBoosting`) | 0.4187 | 0.1362 | 0.9042 |

## Run locally
```bash
pip install -r requirements.txt
python -m src.train
uvicorn api.app:app --reload
streamlit run app/streamlit_app.py
## Live Demo
- [IPL Chase Win Predictor on Streamlit Cloud](https://cricket-win-simulator-ctqzzdkbzoybxrebpnmjji.streamlit.app/)
