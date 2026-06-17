import gradio as gr
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

# ── Φόρτωση ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
artifact   = joblib.load(SCRIPT_DIR / "model.joblib")
pipeline   = artifact["pipeline"]
features   = artifact["feature_names"]
POS        = artifact["positive_label"]
NEG        = artifact["negative_label"]

df         = pd.read_csv(SCRIPT_DIR / "telco_sample.csv")
comparison = pd.read_csv(SCRIPT_DIR / "model_comparison.csv")

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

# ── Tab 1: EDA ────────────────────────────────────────────────────────────────
def eda_plot(feature):
    fig = px.histogram(df, x=feature, color="Churn", barmode="overlay",
                       title=f"{feature} ανά Churn",
                       color_discrete_map={"Yes": "#EF553B", "No": "#636EFA"})
    return fig

# ── Tab 3: Predict ────────────────────────────────────────────────────────────
def predict(tenure, monthly_charges, total_charges, senior_citizen,
            contract_month, internet_fiber, payment_electronic):
    row = pd.DataFrame(0.0, index=[0], columns=features)
    if "tenure"                         in row.columns: row["tenure"]                         = tenure
    if "MonthlyCharges"                 in row.columns: row["MonthlyCharges"]                 = monthly_charges
    if "TotalCharges"                   in row.columns: row["TotalCharges"]                   = total_charges
    if "SeniorCitizen"                  in row.columns: row["SeniorCitizen"]                  = int(senior_citizen)
    if "Contract_Month-to-month"        in row.columns: row["Contract_Month-to-month"]        = int(contract_month)
    if "InternetService_Fiber optic"    in row.columns: row["InternetService_Fiber optic"]    = int(internet_fiber)
    if "PaymentMethod_Electronic check" in row.columns: row["PaymentMethod_Electronic check"] = int(payment_electronic)

    prob       = pipeline.predict_proba(row)[0]
    pred_label = POS if prob[1] >= 0.5 else NEG
    return (
        f"**{'🔴 Θα αποχωρήσει (Churn: Yes)' if pred_label == POS else '🟢 Θα παραμείνει (Churn: No)'}**",
        f"Πιθανότητα αποχώρησης: {prob[1]:.2%}",
        f"Πιθανότητα παραμονής:  {prob[0]:.2%}"
    )

# ── Interface ─────────────────────────────────────────────────────────────────
with gr.Blocks() as app:
    gr.Markdown("# 📡 Telco Customer Churn Predictor")

    with gr.Tab("📊 EDA"):
        gr.Markdown("## Διερευνητική Ανάλυση (EDA)")
        feat_dd = gr.Dropdown(choices=numeric_cols, value=numeric_cols[0], label="Επίλεξε μεταβλητή")
        plot_out = gr.Plot()
        feat_dd.change(fn=eda_plot, inputs=feat_dd, outputs=plot_out)
        gr.Button("Εμφάνιση").click(fn=eda_plot, inputs=feat_dd, outputs=plot_out)

    with gr.Tab("🏆 Model Card"):
        gr.Markdown("## Σύγκριση Μοντέλων")
        gr.Dataframe(value=comparison.round(4), interactive=False)
        gr.Markdown("""
**Βέλτιστο μοντέλο: Logistic Regression (v1)**

Επιλέχθηκε βάσει του υψηλότερου F1-Score (0.637).
Σε ανισόρροπο dataset (73%/27%), το F1-Score είναι καταλληλότερο από το Accuracy.
""")

    with gr.Tab("🔮 Predict"):
        gr.Markdown("## Πρόβλεψη για Νέο Πελάτη")
        with gr.Row():
            tenure          = gr.Slider(0,   72,   value=12,   step=1,   label="Μήνες παραμονής (tenure)")
            monthly_charges = gr.Slider(18,  119,  value=70.0, step=0.5, label="Μηνιαία χρέωση (€)")
            total_charges   = gr.Slider(0,   9000, value=840., step=10,  label="Συνολική χρέωση (€)")
        with gr.Row():
            senior_citizen = gr.Checkbox(label="Ηλικιωμένος (SeniorCitizen)")
            contract_month = gr.Checkbox(label="Σύμβαση Month-to-month")
            internet_fiber = gr.Checkbox(label="Internet: Fiber optic")
            payment_elec   = gr.Checkbox(label="Πληρωμή: Electronic check")
        btn       = gr.Button("🔮 Πρόβλεψη")
        out_label = gr.Markdown()
        out_prob1 = gr.Textbox(label="")
        out_prob2 = gr.Textbox(label="")
        btn.click(predict,
                  inputs=[tenure, monthly_charges, total_charges,
                          senior_citizen, contract_month, internet_fiber, payment_elec],
                  outputs=[out_label, out_prob1, out_prob2])

if __name__ == "__main__":
    app.launch()