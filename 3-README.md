# Fake News Detection with NLP

A notebook that classifies news articles as real or fake, comparing classic machine learning on TF-IDF features with recurrent neural networks.

## Dataset
The True/Fake news dataset: `True.csv` and `Fake.csv`, 44,898 articles in total (labels: 1 = real, 0 = fake). The CSV files are not included in this repo, so download them and update the paths in the notebook.

## Approach
- Text cleaning: lowercase, remove bracketed text, punctuation and words containing digits.
- 80/20 train/test split (`random_state=42`).
- **TF-IDF** (English stop words, `max_df=0.7`) with **Multinomial Naive Bayes** and **Logistic Regression**.
- **LSTM** and **Bi-LSTM** in Keras (5,000-word vocabulary, sequences padded to 300 tokens, 3 epochs).

## Results (test set, from the notebook output)
| Model | Accuracy |
|---|---|
| Naive Bayes (TF-IDF) | 93.4% |
| Logistic Regression (TF-IDF) | 98.3% |
| LSTM | 97.2% |
| Bi-LSTM | 98.1% |

## How to run
```bash
pip install pandas numpy scikit-learn tensorflow jupyter
jupyter notebook "Fake News Detection Web App using NLP and Machine Learning.ipynb"
```

## Notes
The repo contains the modelling notebook only. There is no web app code yet.
