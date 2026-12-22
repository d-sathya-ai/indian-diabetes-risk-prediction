"""Generate a reproducible synthetic Indian-context diabetes dataset.
This is simulated data, not real patient data or clinically validated data.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"data"/"indian_diabetes_synthetic.csv"

def generate_dataset(n=3000,seed=42):
    rng=np.random.default_rng(seed)
    age=rng.integers(18,81,n)
    gender=rng.choice(["Female","Male","Other"],n,p=[.49,.49,.02])
    bmi=np.clip(rng.normal(25.5,4.8,n),15,48).round(1)
    waist=np.clip(68+bmi*1.35+rng.normal(0,8,n),55,145).round(1)
    family=rng.choice(["No","Yes"],n,p=[.68,.32])
    activity=rng.choice(["Low","Moderate","High"],n,p=[.38,.42,.20])
    diet=rng.choice(["Balanced","High carbohydrate","High sugar"],n,p=[.42,.43,.15])
    residence=rng.choice(["Rural","Urban","Semi-urban"],n,p=[.34,.45,.21])
    systolic=np.clip(rng.normal(122,15,n),85,205).round()
    glucose=np.clip(rng.normal(105+(age-40)*.25+(bmi-25)*1.2,22,n),60,250).round()
    hba1c=np.clip(4.8+glucose/100*.8+rng.normal(0,.45,n),3.8,12.5).round(1)
    z=-7+.045*(age-35)+.075*(bmi-23)+.025*(glucose-100)+.8*(family=="Yes")+.65*(activity=="Low")+.45*(diet=="High sugar")+.018*(waist-85)+.012*(systolic-120)
    p=1/(1+np.exp(-z))
    y=rng.binomial(1,p)
    return pd.DataFrame({"age":age,"gender":gender,"bmi":bmi,"waist_circumference_cm":waist,
      "family_history_diabetes":family,"physical_activity":activity,"diet_pattern":diet,
      "residence_type":residence,"systolic_bp":systolic,"fasting_glucose_mg_dl":glucose,
      "hba1c_percent":hba1c,"diabetes_risk":y})

if __name__=="__main__":
    OUT.parent.mkdir(parents=True,exist_ok=True)
    generate_dataset().to_csv(OUT,index=False)
    print(f"Created {OUT}")
