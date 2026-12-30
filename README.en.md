# Movie review sentiment classification

[Version française](README.md)

**A well-tuned linear model correctly classifies 272 of 300 unseen reviews (90.7%), and every decision it makes can be explained.**

![Words that weigh most in the decision](figures/18_importance_modele_final.png)

## The problem

Predict whether a review is positive or negative from its text alone. The hard part: opinions are often indirect (negation, concession, irony).

## Approach

1. **Data**: 2,000 English reviews, half positive and half negative (polarity dataset v2.0, Cornell). Near-duplicates are removed to prevent leakage between training and test.
2. **Preprocessing tested, not assumed**: removing stop words, a common practice, costs 1 to 1.5 points, so they are kept.
3. **Four models** on TF-IDF features, tuned with grid or random search.
4. **Comparison** by 10-fold cross-validation and a Wilcoxon test.
5. **Final test**, run once, on 300 held-out reviews.

## Results

| Model | F1 (10-fold CV) | Test accuracy |
|---|---|---|
| **Linear SVM** | **0.885 ± 0.019** | **90.7%** |
| Logistic regression | 0.876 ± 0.018 | 88.3% |
| Naive Bayes | 0.842 ± 0.025 | 86.0% |
| Random forest | 0.812 ± 0.036 | 83.0% |

On the test set, the SVM reaches an F1 of 0.908 and an AUC of 0.964 (95% confidence interval for accuracy: 87.0% to 93.7%).

**Worth knowing:** the gap between the SVM and logistic regression is not significant (p = 0.084). If speed mattered more, logistic regression would be a sound choice.

## Limitations

- A bag of words captures neither word order nor irony. "*oh great, another two hours of my life I will never get back*" is classified as positive.
- The model ties some actor and film names to a sentiment, which is a bias of the corpus.
- 2,000 English reviews from the 1990s: the model would need revalidating on other texts.

**Next step:** more data, then a pre-trained language model such as BERT.

## Run it

```bash
pip install -r requirements.txt
cd notebook
jupyter notebook classification_sentiment.ipynb
```

The notebook downloads the data. Allow about 25 minutes; the random seed is fixed at 42.

## Contents

| Item | Purpose |
|---|---|
| `notebook/` | Full analysis with outputs (in French) |
| `rapport/rapport.pdf` | Illustrated summary (in French) |
| `figures/` | All 20 charts |

## Context

Team project (three people), Machine Learning course INF6243, Université du Québec en Outaouais, fall 2026. I contributed to every stage: each team member worked across the whole project so that everyone would master the full workflow.

**Skills:** Python, scikit-learn, NLP, TF-IDF, cross-validation, statistical testing, model interpretation.
