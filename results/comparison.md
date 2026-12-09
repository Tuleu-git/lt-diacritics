| Model | Word accuracy | Letter accuracy* | Sentences fully correct |
|---|---|---|---|
| No change (lower bound) | 62.1% | 85.7% | 0.0% |
| Most frequent spelling per word | 94.3% | 98.1% | 50.6% |
| Linear model (logistic regression) | 93.2% | 97.8% | 44.5% |
| BiLSTM (main model) | 96.6% | 98.9% | 67.5% |
| Transformer (alternative spec) | 92.1% | 97.4% | 41.7% |

*Letter accuracy counts only a, c, e, i, s, u, z (the letters that can take a diacritic). Test set: 6775 sentences, 93180 words.
