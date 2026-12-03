# GlucoVision AI — Professional Streamlit Cloud Edition

A redesigned frontend for the existing GlucoVision AI academic research prototype.
The project keeps the Python/scikit-learn forecasting pipeline and uses separate
HTML, CSS and JavaScript files for the dashboard presentation.

## Project structure

```text
GlucoVision_AI_Professional/
├── app.py
├── index.html
├── style.css
├── script.js
├── requirements.txt
└── README.md
```

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository and upload all five project files to its root.
2. In Streamlit Community Cloud, create or edit the app.
3. Select the repository and set the main file path to `app.py`.
4. Deploy.

No separate Node.js build step or FastAPI server is required. Streamlit Cloud runs
the Python backend and the HTML dashboard is embedded by Streamlit.

## Existing ML functionality retained

- Generated demonstration CGM dataset
- CSV upload and column mapping
- Timestamp, glucose, insulin and carbohydrate preprocessing
- Lag, rolling-statistic, insulin, carbohydrate and time-of-day features
- Gradient Boosting, Random Forest and Extra Trees regressors
- 30-minute and 60-minute forecasts
- Chronological 80/20 holdout evaluation
- RMSE, MAE, alert precision, sensitivity and F1
- Model feature importance where supported
- Recent CGM records and project information

## Important notes

- The sample dataset is synthetic demonstration data.
- GMI is a rough estimate calculated from mean glucose; it is not a laboratory HbA1c result.
- The app is an academic research prototype, not a medical device. Predictions must not
  be used for insulin dosing, food choices or treatment decisions.
- The design uses Google Fonts and Chart.js from CDNs. If those services are blocked,
  the dashboard remains readable, but the chart may not render.
- The visual reference includes clinician appointments and medication management. Those
  features are not represented as working controls because the supplied Python project
  does not contain clinician, appointment or medication records.
