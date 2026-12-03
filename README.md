# GlucoVision AI — Layout Fixed Edition

This version addresses the dashboard cards overflowing horizontally and the chart area pushing its grid wider than the available viewport.

## Files
- `app.py` — Streamlit app and existing ML pipeline (Gradient Boosting, Random Forest, Extra Trees; 30- and 60-minute forecasts)
- `index.html` — embedded dashboard markup
- `style.css` — dashboard and Streamlit styling, including responsive overflow fixes
- `script.js` — dashboard values, Chart.js visualization and feature importance rendering
- `requirements.txt` — Python dependencies

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloud
Push all five files to the GitHub repository and set the app entry point to `app.py`.

The embedded dashboard iframe height is set to 1600px to prevent its lower sections from being clipped. The CSS uses minmax(0, ...) grid tracks and min-width: 0 on grid children to prevent horizontal overflow. On smaller screens, dashboard sections stack vertically.

Research prototype only; not for clinical decision-making.


### Layout update
The Model evaluation table is rendered inside the same HTML dashboard iframe, immediately after Model transparency. This prevents it from appearing as a separate Streamlit section below a clipped iframe. The iframe height is set to 2050px to accommodate the full dashboard; the evaluation table can scroll horizontally on narrow screens without shifting the whole page.
