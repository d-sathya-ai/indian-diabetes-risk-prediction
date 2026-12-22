# Indian Diabetes Risk Prediction

A single-page Streamlit demonstration using Logistic Regression, with an Indian-context synthetic dataset and a light blue / teal-blue professional interface.

## Important data and health limitation
The included 3,000-row dataset is synthetically generated. It is **not real Indian patient data**, does not represent a validated clinical population, and the model is not clinically validated. The probability and class label are educational outputs only; they must not be used for diagnosis, screening, treatment, or medical decisions. The 0.50 classification threshold is a modelling choice, not a medical cut-off.

## Run locally (Windows PowerShell)
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
The dataset and trained model are included. To regenerate / retrain:
```powershell
python src/generate_data.py
python src/train_model.py
```

## Project contents
- `app.py` - single-page Streamlit app with patient form, probability gauge, and visualizations
- `data/indian_diabetes_synthetic.csv` - simulated Indian-context records
- `src/generate_data.py` - reproducible dataset generator
- `src/train_model.py` - preprocessing, Logistic Regression training and evaluation
- `models/` - trained model and held-out test metrics

APP URL https://indian-diabetes-risk-prediction.streamlit.app/
