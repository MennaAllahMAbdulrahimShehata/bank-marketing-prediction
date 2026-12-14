# Bank Marketing Prediction

Predicts whether a bank customer will subscribe to a term deposit after a phone campaign.

## Data
[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-additional-full.csv`): 41,188 contacts from a Portuguese bank, 20 input columns (client, campaign and economic indicators). Only **11.3%** said yes.

`duration` (call length) is **removed**: it is only known after the call, so keeping it would leak the answer.

## Results (20% test set)
| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) |
|---|---|---|---|---|
| Always "no" | 0.887 | - | 0.000 | 0.000 |
| Logistic Regression | 0.830 | 0.359 | 0.645 | 0.461 |
| Decision Tree | 0.827 | 0.354 | 0.650 | 0.458 |
| Random Forest | 0.862 | 0.424 | 0.631 | 0.507 |
| **Tuned Random Forest** | 0.861 | 0.423 | 0.633 | 0.507 |

Accuracy is below the "always no" baseline on purpose: that baseline finds no subscribers at all. The model finds about **63%** of them, and about 42% of the people it flags really subscribe. Tuning did not improve on the untuned forest. Numbers can differ slightly between library versions.

## Run
```bash
pip install -r requirements.txt
# put bank-additional-full.csv in data/
python src/train.py
python app.py        # Gradio interface
```

## Structure
- `src/train.py` – preprocessing, model comparison, tuning, saving
- `app.py` – Gradio app
- `notebooks/bank_marketing.ipynb` – exploration and first training run (Colab)

## بالعربي
المشروع بيتوقع هل عميل البنك هيعمل وديعة بعد مكالمة تسويقية. حوالي 11% بس بيوافقوا، فالدقة لوحدها مضللة: الأهم إن الموديل بيلقط حوالي 63% من العملاء اللي هيوافقوا. وشيلنا مدة المكالمة لأنها بتتعرف بعد المكالمة.
