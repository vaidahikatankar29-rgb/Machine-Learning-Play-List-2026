HEAD


# Monthly Sales Prediction (Multiple Linear Regression)
DataWhiz Academy, Nagpur | Phone: 9890849052

This project predicts a company's monthly sales (Rs. lakh) from four advertising budgets
(TV, radio, social media and newspaper, in Rs. thousand) using Multiple Linear Regression.
It is then deployed as a Streamlit web app.

## Files
| File | What it does |
|---|---|
| `data/company_sales.csv` | Dataset: 200 months of budgets and sales (with a few missing values and duplicates for practice) |
| `make_dataset.py` | Creates the dataset again (optional) |
| `Sales_MLR_Project.ipynb` | Full Jupyter notebook: cleaning, EDA charts, model, p-values, assumptions, prediction |
| `train.py` | Trains the model and saves it into `model/` |
| `app.py` | Streamlit web app (single prediction, CSV upload, model details) |
| `model/` | Saved model (`sales_model.joblib`) and its scores (`model_info.json`) |
| `requirements.txt` | Python libraries needed |

## Run on your computer
```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
python train.py
streamlit run app.py
```
The app opens at http://localhost:8501

## Results (test data)
| Metric | Value |
|---|---|
| R² | 0.919 |
| Adjusted R² | 0.910 |
| MAE | 1.02 lakh |
| RMSE | 1.36 lakh |
| 5-fold CV R² | 0.934 |

Radio brings the most sales per rupee, then social media, then TV.
Newspaper is not significant (p = 0.44), so its budget can be moved to other channels.

## Deploy free on Streamlit Community Cloud
1. Upload this folder to a public GitHub repository (keep `model/`, `data/`, `app.py` and `requirements.txt`).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose your repository, branch `main` and main file `app.py`.
4. Click **Deploy**. In 2 to 3 minutes you get a public link to share.
7174136 (Initial commit - DataWhiz Sales MLR Project)
