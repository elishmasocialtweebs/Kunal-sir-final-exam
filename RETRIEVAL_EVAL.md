# Retrieval evaluation

55 questions: 49 answerable (gold document known), 6 unanswerable. 23 chunks from 14 documents. The questions were written by the developer, so the numbers show how well this design works on this question set, not on the hidden exam set.

| Method | Hit@1 | Hit@3 | Hit@5 | MRR@5 | nDCG@5 | Recall@4 | Precision@4 |
|---|---|---|---|---|---|---|---|
| BM25 only | 0.90 | 0.96 | 1.00 | 0.94 | 0.95 | 0.96 | 0.38 |
| char n-gram only | 0.94 | 1.00 | 1.00 | 0.97 | 0.98 | 1.00 | 0.42 |
| hybrid (BM25 + n-gram, RRF) | 0.92 | 1.00 | 1.00 | 0.96 | 0.97 | 0.99 | 0.39 |
| hybrid + document prior | 0.92 | 1.00 | 1.00 | 0.96 | 0.97 | 0.99 | 0.40 |

### Hard questions only (typos, different wording): 9

| Method | Hit@4 |
|---|---|
| BM25 only | 0.89 |
| char n-gram only | 1.00 |
| hybrid (BM25 + n-gram, RRF) | 1.00 |
| hybrid + document prior | 1.00 |

### Context size

Average retrieved context: 1034 characters, against 5574 characters for all documents (19% of the full policy set).

### Abstention signal (weak match)

- Unanswerable questions flagged weak: 6/6
- Answerable questions wrongly flagged weak: 5/49
  - false alarm: Can I get my application fee back if I change my mind?
  - false alarm: How long does application review take?
  - false alarm: What is the yearly tuition for BBA?
  - false alarm: wat is the fess for bba
  - false alarm: scholorship for low income family

### Retrieval misses for the hybrid method at k=4: 0

