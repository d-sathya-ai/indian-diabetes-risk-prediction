"""Train and evaluate the Logistic Regression model."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler

ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/"data"/"indian_diabetes_synthetic.csv")
X=df.drop(columns="diabetes_risk"); y=df["diabetes_risk"]
cat=["gender","family_history_diabetes","physical_activity","diet_pattern","residence_type"]
num=[c for c in X.columns if c not in cat]
prep=ColumnTransformer([
 ("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),
 ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),cat)])
pipe=Pipeline([("preprocessor",prep),("classifier",LogisticRegression(max_iter=1500,class_weight="balanced",random_state=42))])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
pipe.fit(Xtr,ytr)
pred=pipe.predict(Xte); prob=pipe.predict_proba(Xte)[:,1]
metrics={"accuracy":accuracy_score(yte,pred),"precision":precision_score(yte,pred,zero_division=0),
 "recall":recall_score(yte,pred,zero_division=0),"f1":f1_score(yte,pred,zero_division=0),"roc_auc":roc_auc_score(yte,prob)}
(ROOT/"models").mkdir(exist_ok=True)
joblib.dump(pipe,ROOT/"models"/"diabetes_logistic_regression.joblib")
(ROOT/"models"/"metrics.json").write_text(json.dumps({k:float(v) for k,v in metrics.items()},indent=2))
print(json.dumps(metrics,indent=2))
