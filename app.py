import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "indian_diabetes_synthetic.csv"
MODEL_PATH = ROOT / "models" / "diabetes_logistic_regression.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

st.set_page_config(page_title="Swasthya | Diabetes Risk", page_icon="💠", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:#F2F8FC;color:#17364D;}
[data-testid="stHeader"] {background:rgba(242,248,252,.92);}
.block-container {padding-top:2rem;padding-bottom:2rem;max-width:1400px;}
h1,h2,h3 {color:#173F5F!important;font-weight:800!important;}
p,label,span {color:#426176;}
.hero {background:linear-gradient(120deg,#DCEFFA,#EAF7F8);padding:28px 32px;border:1px solid #C9E3F0;border-radius:20px;margin-bottom:20px;}
.hero h1 {margin:0;color:#164B70!important;font-size:2.1rem;}
.hero p {margin:8px 0 0;color:#456A80;}
div[data-testid="stMetric"] {background:#FFFFFF;border:1px solid #D8E8F1;padding:17px;border-radius:15px;box-shadow:0 4px 14px rgba(33,91,125,.05);}
div[data-testid="stMetricValue"] {color:#167CA5!important;font-weight:800;}
div[data-testid="stMetricLabel"] {color:#527084!important;}
div[data-testid="stForm"] {background:#FFFFFF;border:1px solid #D8E8F1;border-radius:17px;padding:20px;}
.stButton>button,.stFormSubmitButton>button {background:#167FA8;color:white;border:0;border-radius:10px;font-weight:700;padding:.65rem 1.2rem;}
.stButton>button:hover,.stFormSubmitButton>button:hover {background:#116487;color:white;}
[data-testid="stPlotlyChart"] {background:#FFFFFF;border:1px solid #DCEAF2;border-radius:15px;padding:8px;}
[data-testid="stDataFrame"] {border:1px solid #DCEAF2;border-radius:12px;}
div[data-baseweb="select"]>div, input {border-color:#BBD7E6!important;border-radius:9px!important;}
.small-note {font-size:.88rem;color:#648094;}
.result {background:#E3F4F8;border:1px solid #B8DFEA;border-radius:16px;padding:18px;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

df=load_data()
model=load_model()
metrics=json.loads(METRICS_PATH.read_text())
st.markdown("""
<div class="hero">
  <h1>💠 Swasthya | Diabetes Risk Prediction</h1>
  <p>Indian-context health analytics · Logistic Regression · Interactive risk assessment</p>
</div>
""", unsafe_allow_html=True)

st.info("Educational demonstration only. The dataset is synthetically generated for this project; predictions are not clinically validated and must not be used for diagnosis or treatment decisions.")

st.subheader("Patient risk assessment")
with st.form("risk_form"):
    c1,c2,c3=st.columns(3)
    with c1:
        age=st.slider("Age (years)",18,85, forty:=40)
        gender=st.selectbox("Gender",["Female","Male","Other"])
        bmi=st.number_input("BMI (kg/m²)",min_value=12.0,max_value=55.0,value=25.0,step=.1)
        waist=st.number_input("Waist circumference (cm)",min_value=45.0,max_value=160.0,value=88.0,step=1.0)
    with c2:
        family=st.selectbox("Family history of diabetes",["No","Yes"])
        activity=st.selectbox("Physical activity",["Low","Moderate","High"])
        diet=st.selectbox("Diet pattern",["Balanced","High carbohydrate","High sugar"])
        residence=st.selectbox("Residence type",["Rural","Urban","Semi-urban"])
    with c3:
        systolic=st.number_input("Systolic blood pressure (mmHg)",min_value=70,max_value=230,value=120)
        glucose=st.number_input("Fasting glucose (mg/dL)",min_value=40,max_value=350,value=100)
        hba1c=st.number_input("HbA1c (%)",min_value=3.0,max_value=18.0,value=5.5,step=.1)
    submitted=st.form_submit_button("Assess risk",use_container_width=True)

if submitted:
    patient=pd.DataFrame([{"age":age,"gender":gender,"bmi":bmi,"waist_circumference_cm":waist,
      "family_history_diabetes":family,"physical_activity":activity,"diet_pattern":diet,
      "residence_type":residence,"systolic_bp":systolic,"fasting_glucose_mg_dl":glucose,"hba1c_percent":hba1c}])
    probability=float(model.predict_proba(patient)[0,1])
    prediction=int(probability>=.5)
    st.markdown("### Assessment result")
    left,right=st.columns([1,2])
    with left:
        st.metric("Model-estimated probability",f"{probability*100:.1f}%")
        st.metric("Classification at 0.50 threshold","Higher model risk" if prediction else "Lower model risk")
    with right:
        fig=go.Figure(go.Indicator(mode="gauge+number",value=probability*100,number={"suffix":"%"},
          gauge={"axis":{"range":[0,100]},"bar":{"color":"#1685AE"},"steps":[{"range":[0,50],"color":"#DDF0F7"},{"range":[50,100],"color":"#B9DFE9"}]}))
        fig.update_layout(height=240,margin=dict(l=20,r=20,t=25,b=10),paper_bgcolor="white")
        st.plotly_chart(fig,use_container_width=True)
    st.caption("The 0.50 threshold is a modelling choice, not a medical cut-off. This result is not a diagnosis.")

st.divider()
st.subheader("Dataset insights")
k1,k2,k3,k4=st.columns(4)
k1.metric("Synthetic records",f"{len(df):,}")
k2.metric("Positive labels",f"{int(df.diabetes_risk.sum()):,}")
k3.metric("Average age",f"{df.age.mean():.1f} years")
k4.metric("Average BMI",f"{df.bmi.mean():.1f}")

a,b=st.columns(2)
with a:
    fig=px.histogram(df,x="age",color=df["diabetes_risk"].map({0:"No diabetes label",1:"Diabetes label"}),
       barmode="overlay",opacity=.72,color_discrete_sequence=["#8CC9DE","#167FA8"],
       labels={"color":"Synthetic label","age":"Age (years)"},title="Age distribution by synthetic label")
    st.plotly_chart(fig,use_container_width=True)
with b:
    fig=px.box(df,x=df["diabetes_risk"].map({0:"No diabetes label",1:"Diabetes label"}),y="bmi",
       color=df["diabetes_risk"].map({0:"No diabetes label",1:"Diabetes label"}),
       color_discrete_sequence=["#8CC9DE","#167FA8"],labels={"x":"Synthetic label","bmi":"BMI"},
       title="BMI distribution by synthetic label")
    st.plotly_chart(fig,use_container_width=True)

c,d=st.columns(2)
with c:
    rate=df.groupby("family_history_diabetes",as_index=False)["diabetes_risk"].mean()
    rate["rate_pct"]=rate.diabetes_risk*100
    fig=px.bar(rate,x="family_history_diabetes",y="rate_pct",color="family_history_diabetes",
       color_discrete_sequence=["#8CC9DE","#167FA8"],title="Synthetic positive-label rate by family history",
       labels={"family_history_diabetes":"Family history","rate_pct":"Positive label (%)"})
    st.plotly_chart(fig,use_container_width=True)
with d:
    corr=df.select_dtypes(include="number").corr()
    fig=px.imshow(corr,text_auto=".2f",color_continuous_scale=["#EAF5FA","#8CC9DE","#167FA8"],
       title="Numeric feature correlation")
    st.plotly_chart(fig,use_container_width=True)

st.divider()
st.subheader("Model performance")
m1,m2,m3,m4,m5=st.columns(5)
m1.metric("Accuracy",f"{metrics['accuracy']:.3f}")
m2.metric("Precision",f"{metrics['precision']:.3f}")
m3.metric("Recall",f"{metrics['recall']:.3f}")
m4.metric("F1-score",f"{metrics['f1']:.3f}")
m5.metric("ROC-AUC",f"{metrics['roc_auc']:.3f}")
st.caption("Metrics use a held-out 20% test split from the synthetic dataset. They measure performance on simulated data only.")

st.subheader("Preview data")
st.dataframe(df.head(12),use_container_width=True,hide_index=True)
st.download_button("Download synthetic dataset (CSV)",df.to_csv(index=False).encode("utf-8"),
                   file_name="indian_diabetes_synthetic.csv",mime="text/csv")
st.markdown('<p class="small-note">Project: Indian-context Diabetes Risk Prediction · Algorithm: Logistic Regression · Built for learning and demonstration.</p>',unsafe_allow_html=True)
