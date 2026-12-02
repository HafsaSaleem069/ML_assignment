# Titanic and Heart Disease Prediction — Streamlit App

This Streamlit app contains two teaching demos: Titanic passenger survival and heart disease prediction. Run it locally with:

```bash
cd streamlit-app
pip install -r requirements.txt
streamlit run app.py
```

Deploy on Streamlit Community Cloud by selecting this repository, the `main` branch, and `streamlit-app/app.py` as the main file. Keep `svc_trained_model.pkl` and `heart_svc_model.pkl` beside `app.py` when deploying.

## Heart disease model

The heart demo uses exactly four attributes from the Cleveland subset of the UCI Heart Disease dataset: age, sex, chest-pain type, and maximum heart rate achieved (`thalach`). The model is a scikit-learn pipeline with standardized inputs and an RBF Support Vector Classifier. Target values 0 are treated as disease absent; values 1–4 are treated as disease present. The serialized model was trained on the 303 complete records in `../heart-disease/heart+disease/processed.cleveland.data`.

This is a teaching example, not a clinical diagnostic tool. Its prediction should not guide health decisions.
