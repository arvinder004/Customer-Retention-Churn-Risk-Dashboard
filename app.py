import streamlit as st
import pandas as pd
import shap
import matplotlib.pyplot as plt
import mlflow.xgboost
from src import data_loader
import os
import xgboost as xgb

st.set_page_config(page_title="Churn Risk Dashboard", layout="wide")

@st.cache_resource
def load_latest_model():
    """
    Connects to MLFlow and loads the model from the last successful run
    """
    try:
        experiment = mlflow.get_experiment_by_name('TELCO_CHURN_PREDICTION')
        if experiment is None:
            st.error("No MLFlow experiment found.")
            return None
        
        runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], order_by=['start_time DESC'])
        latest_run_id = runs.iloc[0]['run_id']

        model_uri = f"runs:/{latest_run_id}/churn_xgb_model"
        model = mlflow.xgboost.load_model(model_uri)
        return model
    

    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_resource   
def load_model():
    """
    Production: Loads the standalone JSON file.
    Fallback: Tries MLflow if JSON is missing.
    """

    if os.path.exists("final_model.json"):
        model = xgb.XGBClassifier()
        model.load_model("final_model.json")
        return model

    st.error("Model file not found.")
    return None

raw_df = data_loader.load_and_clean_data()
x_encoded, _ = data_loader.prepare_features(raw_df)

model = load_model()

if model:
    probabilities = model.predict_proba(x_encoded)[:, 1]
    
    display_df = raw_df.copy()
    display_df['Risk Score'] = probabilities
    display_df['Risk Score'] = display_df['Risk Score'].round(2)

    st.title("Churn Risk Dashboard (Powered by MLflow)")
    
    risk_threshold = 0.5
    at_risk_df = display_df[display_df['Risk Score'] > risk_threshold]
    
    col1, col2 = st.columns(2)
    col1.metric("Customers at Risk", len(at_risk_df))
    col2.metric("Revenue at Risk", f"${at_risk_df['MonthlyCharges'].sum():,.0f}")
    
    st.divider()
    
    col_list, col_detail = st.columns([2, 1])
    
    with col_list:
        st.subheader("Action List")
        table_df = at_risk_df[['customerID', 'Risk Score', 'MonthlyCharges', 'Contract']]
        table_df = table_df.sort_values(by='Risk Score', ascending=False)
        
        event = st.dataframe(
            table_df, 
            selection_mode="single-row", 
            on_select="rerun",
            hide_index=True,
            use_container_width=True
        )

    with col_detail:
        if len(event.selection.rows) > 0:
            selected_index = event.selection.rows[0]
            selected_id = table_df.iloc[selected_index]['customerID']
            
            # Find original data row
            original_idx = display_df[display_df['customerID'] == selected_id].index[0]
            customer_data = x_encoded.loc[[original_idx]]
            
            st.subheader("Analysis")
            st.write(f"Customer: {selected_id}")
            
            # SHAP
            explainer = shap.TreeExplainer(model)
            shap_values = explainer(customer_data)
            
            fig, ax = plt.subplots()
            shap.plots.waterfall(shap_values[0], max_display=7, show=False)
            st.pyplot(fig)
            
            # Simulation (Simplified)
            st.write("---")
            st.write("**Simulation**")
            new_charges = st.number_input("New Monthly Charge", value=float(raw_df.loc[original_idx, 'MonthlyCharges']))
            
            if st.button("Recalculate Risk"):
                sim_data = customer_data.copy()
                sim_data['MonthlyCharges'] = new_charges
                new_prob = model.predict_proba(sim_data)[:, 1][0]
                st.metric("New Risk Score", f"{new_prob:.2f}")

        else:
            st.info("Select a customer.")