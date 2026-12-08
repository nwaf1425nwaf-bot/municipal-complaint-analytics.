# Municipal Complaint Processing Analytics — Riyadh 940

Educational Streamlit prototype for exploring publicly released Riyadh 940 municipal complaint records.

This application predicts **experimental long-closure classifications**, NOT official overdue cases or service-level agreement (SLA) violations.

## Required project files
- `app.py` — Streamlit interface
- `Riyadh_940_Model_Ready.csv` — cleaned public dataset
- `riyadh_model.joblib` — saved Random Forest pipeline
- `requirements.txt` — Python dependencies

## Run locally
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Data and limitations
- Data source: published Riyadh 940 municipal complaints; **not** Hail Municipality's internal data.
- The long-closure label is derived from an experimental percentile-based cutoff.
- Official closure-time units and service deadlines have not been verified.
- Predictions are for educational demonstration, require human review, and are **not integrated with Balady or any governmental system**.

## Cloud deployment
Once `app.py`, `requirements.txt`, `riyadh_model.joblib`, and `Riyadh_940_Model_Ready.csv` are all in this repository, deploy at https://share.streamlit.io using branch `main` and entry point `app.py`.
