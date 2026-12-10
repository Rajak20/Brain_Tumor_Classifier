# NeuroScan — Brain Tumor MRI Classifier

## Files
- `app.py` — Streamlit interface
- `best_brain_tumor_model.keras` — your trained model
- `requirements.txt` — dependencies

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Important: verify class order
The model file confirms a 224×224 RGB input and a 4-unit softmax output with an EfficientNetB0 backbone. It does **not** contain the human-readable class names or their training index order.

In `app.py`, update `CLASS_NAMES` to match the exact class index order used during training (for example, the `class_indices` dictionary from `flow_from_directory` or your dataset loader). The default names are a common four-class brain MRI set, but the order must be verified before relying on displayed labels.

## Preprocessing
The model graph contains an internal multiply-by-255 operation, so the app scales uploaded RGB pixels to `[0, 1]` before prediction. Input is resized to 224×224.

## Medical safety
This is an educational prototype only, not a diagnostic tool. Never use its output for clinical decisions.
