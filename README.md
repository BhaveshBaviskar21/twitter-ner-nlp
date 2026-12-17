# Twitter Named Entity Recognition (NER) — BiLSTM-CRF, Word2Vec & BERT

Extracting people, places, companies, products and media titles directly from noisy tweet text, without relying on hashtags.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers-FFD21E?logo=huggingface&logoColor=black)
![NLP](https://img.shields.io/badge/NLP-Sequence%20Labeling-blue)

---

## Business problem

Twitter produces huge volumes of unstructured text every day. Hashtags are an unreliable signal for trends: they are inconsistent, ambiguous and often missing. This project builds and compares **Named Entity Recognition** models that find and classify entities straight from the tweet text, so that downstream systems (trend detection, content recommendation, ad targeting) can work from what people actually write.

## Dataset

- **WNUT-16** Twitter NER corpus in CoNLL **BIO** format
- Train: 2,394 tweets / 46,469 tokens / 10,586 unique words
- Test: 3,850 tweets / 61,908 tokens / 18,320 unique words
- **21 tags** across 10 entity types: `person`, `geo-loc`, `company`, `facility`, `product`, `musicartist`, `movie`, `tvshow`, `sportsteam`, `other`
- Heavily imbalanced: ~95% of tokens are `O` (non-entity)

## Approach

1. **EDA** – tag distribution, tweet length (mostly 15–25 tokens, max 40), word length (long tokens are URLs), class imbalance analysis.
2. **Preprocessing** – custom CoNLL parser, sentence grouping, word/tag → integer vocabularies, padding to length 50.
3. **Model 1: BiLSTM-CRF** – trainable embeddings → 2 × Bidirectional LSTM → dropout → CRF output layer (`tensorflow-addons`) to enforce valid tag sequences. Early stopping + model checkpointing.
4. **Model 2: BiLSTM-CRF + Word2Vec** – same architecture initialised with 200-dimension **Word2Vec** embeddings trained with Gensim on the tweet corpus.
5. **Model 3: BERT** – `bert-base-uncased` fine-tuned for token classification (Hugging Face `TFBertForTokenClassification`), with WordPiece tokenisation and sub-token label alignment.
6. **Evaluation** – accuracy, precision/recall/F1 (scikit-learn token level, `seqeval` entity level), confusion matrices, learning curves, and inference on custom sentences.

## Results (held-out WNUT-16 test set)

| Model | Token accuracy | Weighted F1 | Macro F1 |
|---|---|---|---|
| BiLSTM-CRF | 73% | 0.78 | 0.06 |
| BiLSTM-CRF + Word2Vec | **79%** | **0.82** | 0.07 |
| BERT (`bert-base-uncased`, entity-level `seqeval`) | — | 0.45 | **0.32** |

**How to read this:** the BiLSTM token scores look high because the `O` class dominates. The macro F1, which weights every entity type equally, shows that BERT is far better at actually finding rare entities (0.32 vs 0.07). This is why the study treats **F1, not accuracy, as the real measure of NER quality**.

## Key insights

- CRF decoding improves entity boundaries and prevents invalid tag sequences (e.g. `I-` without `B-`).
- Pre-trained Word2Vec embeddings lift the BiLSTM from 73% to 79% token accuracy.
- Transformer subword tokenisation handles slang, misspellings and rare words better, which raises recall on rare entity types.
- Early stopping is essential: training accuracy keeps rising while validation loss starts climbing after a few epochs.

## Recommendations

- Use transformer models for production Twitter NER, ideally with CRF decoding on top.
- Handle the class imbalance with class-weighted or focal loss.
- Retrain regularly, because Twitter language drifts quickly.
- Feed extracted entities into trend detection and recommendation systems beyond hashtags.

## Tech stack

Python · TensorFlow / Keras · TensorFlow Addons (CRF) · Hugging Face Transformers · Gensim (Word2Vec) · scikit-learn · seqeval · pandas · NumPy · Matplotlib · Seaborn · Google Colab

## Repository contents

```
twitter-ner-nlp/
├── twitter_ner_casestudy.pdf   # Full notebook export: code, outputs, charts and conclusions
└── README.md
```

## Skills demonstrated

`Natural Language Processing` · `Sequence labeling` · `Deep learning (BiLSTM, CRF)` · `Transfer learning (BERT fine-tuning)` · `Word embeddings` · `Handling imbalanced data` · `Model evaluation & comparison` · `Data storytelling`

## Limitations & next steps

- Try DistilBERT, RoBERTa / BERTweet (pre-trained on tweets) and span-based NER models.
- Add a BERT + CRF head and class-weighted loss to push macro F1 higher.
- Package the best model behind a small inference API.

## Author

**Bhavesh Baviskar** · [GitHub](https://github.com/BhaveshBaviskar21)
