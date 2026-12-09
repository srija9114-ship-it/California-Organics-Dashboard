# California Organic Waste Analytics | BANA 212 Team 10

Streamlit dashboard for reported recycling/composting organic outflows. Includes executive summary, descriptive analytics, held-out performance and interactive predictions. Models were fitted offline using the final notebook and supplied November 2026 Excel snapshot; the app loads the saved bundle without retraining. The original notebook remains unchanged. CSVs are derived data and evaluation outputs.

## Deploy
Upload all extracted files to the root of a GitHub repository. In Streamlit Community Cloud select that repository, branch main, app.py, and Python 3.13 in Advanced settings. Deploy. For local use, install requirements and run `streamlit run app.py`.

The notebook requires California_Waste_Outflows_Nov2026.xlsx (original source dataset, supplied separately). For full reproducibility upload the source dataset too if authorized. The app itself does not require it. Model settings are fixed, not tuned. Results are evaluated on 2026 Q1–Q2; future predictions are not independently validated.
