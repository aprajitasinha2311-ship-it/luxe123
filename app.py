
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve
from sklearn.cluster import KMeans
from mlxtend.frequent_patterns import apriori, association_rules
import plotly.express as px

st.set_page_config(layout="wide")
st.title("🚀 LuxeLoop FINAL FIXED Dashboard")

df = pd.read_csv("sample_training_data.csv")

# Encode
df_enc = df.copy()
for col in df_enc.select_dtypes(include='object').columns:
    df_enc[col] = LabelEncoder().fit_transform(df_enc[col])

section = st.sidebar.radio("Navigation",[
"Overview","Descriptive Analytics","Classification","Regression","Clustering","Association Rules","Recommendations"
])

# Overview
if section=="Overview":
    st.metric("Users",len(df))
    st.metric("Avg Spend",int(df.max_spend.mean()))
    st.metric("Conversion %",round(df.luxe_loop_interest.mean()*100,2))

# Descriptive
if section=="Descriptive Analytics":
    st.plotly_chart(px.histogram(df,x="max_spend",title="Spend Distribution"))
    st.plotly_chart(px.box(df,x="city_tier",y="max_spend",title="Spend by City Tier"))
    st.plotly_chart(px.bar(df.groupby("income_group").size().reset_index(name="count"),
                          x="income_group",y="count",title="Income Distribution"))

# Prepare ML
X = df_enc.drop("luxe_loop_interest",axis=1)
y = df_enc["luxe_loop_interest"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

clf = RandomForestClassifier()
clf.fit(X_train,y_train)

# Classification
if section=="Classification":
    pred = clf.predict(X_test)
    st.write("Accuracy",accuracy_score(y_test,pred))
    st.write("Precision",precision_score(y_test,pred))
    st.write("Recall",recall_score(y_test,pred))
    st.write("F1",f1_score(y_test,pred))
    prob = clf.predict_proba(X_test)[:,1]
    fpr,tpr,_ = roc_curve(y_test,prob)
    st.plotly_chart(px.area(x=fpr,y=tpr,title="ROC Curve"))

# Regression FIX
reg = RandomForestRegressor()
reg.fit(X_train,df_enc.loc[X_train.index,"max_spend"])

if section=="Regression":
    preds = reg.predict(X_test)
    plot_df = pd.DataFrame({"Actual": df_enc.loc[X_test.index,"max_spend"], "Predicted": preds})
    st.plotly_chart(px.scatter(plot_df, x="Actual", y="Predicted", title="Actual vs Predicted Spend"))

# Clustering FIX
if section=="Clustering":
    scaler = StandardScaler()
    clusters = KMeans(n_clusters=4,random_state=42).fit_predict(scaler.fit_transform(X))
    df["cluster"]=clusters
    st.plotly_chart(px.scatter(df,x="max_spend",y="trust_score",color=df["cluster"].astype(str),
                              title="Customer Segments"))

# Association FIX (critical)
if section=="Association Rules":
    st.subheader("Association Rules (Fixed)")
    dummies = pd.get_dummies(df[["income_group","city_tier","purchase_frequency","preowned_willingness"]])

    freq = apriori(dummies, min_support=0.05, use_colnames=True)

    if freq.empty:
        st.warning("No frequent itemsets found. Try lowering support.")
    else:
        rules = association_rules(freq, metric="confidence", min_threshold=0.3)

        if rules.empty:
            st.warning("No rules found. Try lowering confidence.")
        else:
            st.dataframe(rules[["antecedents","consequents","support","confidence","lift"]])

# Recommendations
if section=="Recommendations":
    st.success("Target high income + high trust users")
    st.info("Use discounts for deal seekers")
    st.warning("Improve trust for low-conversion users")
