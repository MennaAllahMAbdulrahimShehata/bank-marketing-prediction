from pathlib import Path

import gradio as gr
import joblib
import pandas as pd
import numpy as np

# Load the files produced by src/train.py
MODELS = Path(__file__).resolve().parent / "models"
model = joblib.load(MODELS / "bank_marketing_model.pkl")
metadata = joblib.load(MODELS / "bank_marketing_metadata.pkl")

features = metadata["feature_columns"]
cat_cols = metadata["categorical_columns"]

# Extract valid categorical choices from the fitted encoder
preprocessor = model.named_steps["preprocessing"]

def get_encoder(transformer):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    if isinstance(transformer, OneHotEncoder):
        return transformer
    if isinstance(transformer, Pipeline):
        for _, step in transformer.steps:
            result = get_encoder(step)
            if result is not None:
                return result
    return None

choices = {}

for name, transformer, columns in preprocessor.transformers_:
    if name == "remainder" or columns is None:
        continue

    if isinstance(columns, slice):
        selected = features[columns]
    elif isinstance(columns, (list, tuple, np.ndarray, pd.Index)):
        selected = list(columns)
    else:
        selected = [columns]

    encoder = get_encoder(transformer)

    if encoder is not None:
        for col, values in zip(selected, encoder.categories_):
            choices[col] = [str(v) for v in values]

# Build the interface
with gr.Blocks(title="Bank Marketing AI") as demo:
    gr.Markdown("# Bank Marketing Prediction")
    gr.Markdown("Enter customer details to predict term-deposit subscription.")

    fields = []

    for col in features:
        if col in choices:
            field = gr.Dropdown(
                choices=choices[col],
                value=choices[col][0],
                label=col.replace("_", " ").title()
            )
        else:
            field = gr.Number(
                value=0,
                label=col.replace("_", " ").title()
            )
        fields.append(field)

    button = gr.Button("Predict", variant="primary")
    result = gr.Textbox(label="Prediction")
    probability = gr.Textbox(label="Probability of subscription")

    def predict(*values):
        row = pd.DataFrame(
            [dict(zip(features, values))],
            columns=features
        )

        prediction = model.predict(row)[0]
        message = (
            "Likely to subscribe (Yes)"
            if str(prediction).lower() == "yes"
            else "Unlikely to subscribe (No)"
        )

        prob = "Not available"
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(row)[0]
            classes = list(model.classes_)
            if "yes" in classes:
                prob = f"{probs[classes.index('yes')] * 100:.2f}%"

        return message, prob

    button.click(
        predict,
        inputs=fields,
        outputs=[result, probability]
    )

print("Launching interface...")
demo.launch()

