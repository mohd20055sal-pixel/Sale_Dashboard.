# Sales Intelligence Dashboard & Forecasting API

Final-year BCA project: an interactive sales dashboard plus a Flask REST API for data cleaning, machine learning, visualization and report export.

**Dataset:** US retail sales, 2015-2018 - 9,800 records, 4,922 orders, 793 customers, 3 product categories, 4 regions.

## Features

### Dashboard (`sales_dashboard.html`)
- KPI cards and interactive charts built with HTML, JavaScript and Chart.js
- Revenue trend, year-over-year by category, sub-category, region, state, shipping mode, top customers and top products
- Choose the X-axis and metric and the chart updates instantly

### Flask API (`sales_api.py`) - 18 endpoints
- **Data cleaning:** data-quality summary, cleaning report, cleaned CSV download
- **Machine learning (Scikit-learn):** polynomial-regression sales forecast, Gradient Boosting sales prediction, Random Forest feature importance, K-Means customer segmentation, IQR / Z-score anomaly detection
- **Visualization (Matplotlib, Seaborn):** trend, heatmap, correlation and forecast plots
- **Export:** CSV, multi-sheet Excel workbook and PDF report

## Tech Stack
Python, Flask, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, openpyxl, ReportLab, HTML, JavaScript, Chart.js

## Project Files
| File | Purpose |
|------|---------|
| `sales_dashboard.html` | Dashboard (front end) |
| `sales_api.py` | Flask API (cleaning, ML, charts, export) |
| `sales.csv` | Sales dataset |

## How to Run

**Dashboard:** download `sales_dashboard.html` and open it in a browser.

**API:**
```bash
pip install flask pandas numpy scikit-learn matplotlib seaborn openpyxl reportlab
python sales_api.py
```
Then open `http://127.0.0.1:5000/` to see all endpoints. Keep `sales.csv` in the same folder as `sales_api.py`.

## Author
Mohammed Faisal - BCA graduate, Osmania University
[LinkedIn](https://www.linkedin.com/in/mohd-faisal-57903730a)# Sale_Dashboard.
