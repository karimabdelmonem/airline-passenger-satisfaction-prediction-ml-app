# Airline Passenger Satisfaction

A machine learning project that predicts whether an airline passenger is **satisfied** or **neutral/dissatisfied** based on flight experience and service ratings.
---

## Notebooks

| File | Description |
|------|-------------|
| `Preprocessing.ipynb` | EDA, visualisations, outlier detection, encoding, scaling, save processed data |
| `Modeling.ipynb` | Train 3 models, compare them, ROC curve, GridSearch, save best model |
| `app.py` | Streamlit deployment app |

---

## Models Used

| Model | Notes |
|-------|-------|
| Logistic Regression | Simple linear baseline |
| Random Forest | Ensemble of decision trees |
| XGBoost | Gradient boosting — usually best performer |

---

## Evaluation Metrics

- **Accuracy** — overall correct predictions
- **Precision** — of predicted positives, how many are correct
- **Recall** — of actual positives, how many were caught
- **F1 Score** — harmonic mean of precision and recall
- **AUC-ROC** — area under the ROC curve

---

## How to Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Run notebooks in order**
```
Preprocessing.ipynb  →  Modeling.ipynb
```

**3. Launch the app**
```bash
streamlit run app.py
```

---

## Dataset

[Airline Passenger Satisfaction — Kaggle](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)

| Column | Description |
|--------|-------------|
| Gender | Male / Female |
| Customer Type | Loyal / Disloyal |
| Age | Passenger age |
| Type of Travel | Business / Personal |
| Class | Business / Eco / Eco Plus |
| Flight Distance | Distance in miles |
| Service ratings | 14 service features rated 0–5 |
| Departure/Arrival Delay | Delay in minutes |
| **satisfaction** | Target — satisfied / neutral or dissatisfied |

---

## App Preview

- Dark mode UI
- All inputs in the **sidebar**
- Press **Predict** → shows 😊 Satisfied or 😞 Dissatisfied with confidence score
