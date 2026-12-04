# IR TP3: Information Retrieval Models and Similarity

## Group Members
- Brahim Mehdi Boussada (Master 2 Computer Science - HIS University)

## Environment
- **Python version:** 3.13.18
- **External dependencies:** listed in `requirements.txt` (`pandas`, `scikit-learn` for validation only).

## Repository Structure
```text
tp3-web_info_retrieval/
├── README.md
├── TP3_WEB_INFO_RETRIEVAL_Brahim_Mehdi_Boussada.ipynb
├── requirements.txt
├── data/
│   └── corpus.csv
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── boolean_model.py
│   ├── similarity.py
│   ├── vector_space_model.py
│   ├── bm25.py
│   └── ranking.py
├── tests/
│   ├── test_boolean_model.py
│   ├── test_similarity.py
│   ├── test_vector_space_model.py
│   └── test_bm25.py
└── report/
    ├── TP3_report.pdf
    └── results/
        ├── similarity_results.csv
        ├── tfidf_results.csv
        ├── bm25_parameter_comparison.csv
        └── comparative_evaluation.csv
```

## Installation & Execution
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run unit tests from the repository root:
   ```bash
   python -m unittest discover -s tests -v
   ```
3. Open and run `TP3_WEB_INFO_RETRIEVAL_Brahim_Mehdi_Boussada.ipynb` (in Google Colab or Jupyter Notebook). All core algorithms are imported directly from `src/`.

## Module Overview
- `src/preprocessing.py`: Shared lowercase + regex (`[a-z0-9]+`) tokenizer and CSV corpus loader reused identically across all documents, queries, and models.
- `src/boolean_model.py`: Inverted index (`term -> set[doc_id]`), set-based `AND`/`OR`/`NOT` operators, and a recursive-descent parser with parentheses and step tracing.
- `src/similarity.py`: From-scratch `jaccard_similarity`, `dice_similarity`, `dot_product`, `vector_norm`, and `cosine_similarity` with documented empty-set (`1.0`) and zero-vector (`0.0`) conventions.
- `src/vector_space_model.py`: From-scratch sorted vocabulary, DF, $\text{IDF}(t) = \ln(N/df(t))$, raw-TF TF-IDF matrix, and cosine ranking with deterministic tie-breaking (`doc_id` ascending).
- `src/bm25.py`: From-scratch corpus statistics and Okapi BM25 scoring with $\text{IDF}(t) = \ln(1 + (N - df(t) + 0.5)/(df(t) + 0.5))$ and parameter sweeps over $k_1$ and $b$.
- `src/ranking.py`: Multi-model evaluation pipeline combining Boolean, Jaccard, Dice, TF-IDF/Cosine, and BM25.

## Implementation Choices
- **Preprocessing:** Lowercase + alphanumeric tokenization without stemming or stop-word removal, applied identically to corpus documents and queries.
- **Validation:** `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`) is used strictly to validate the from-scratch VSM implementation.
- **Tie-breaking:** All ranked lists sort by descending score, then ascending `doc_id`.

## Comparative Summary
| Query | Boolean (AND) | Jaccard Top 3 | Dice Top 3 | TF-IDF/Cosine Top 3 | BM25 Top 3 |
| --- | --- | --- | --- | --- | --- |
| machine learning | D1, D3, D6 | D1 (0.400), D3 (0.400), D6 (0.333) | D1 (0.571), D3 (0.571), D6 (0.500) | D1 (0.485), D3 (0.485), D6 (0.348) | D1 (1.910), D3 (1.910), D6 (1.754) |
| information retrieval | D2, D3 | D2 (0.400), D3 (0.400), D5 (0.167) | D2 (0.571), D3 (0.571), D5 (0.286) | D2 (0.632), D3 (0.485), D5 (0.204) | D2 (1.910), D3 (1.910), D5 (0.955) |
| search algorithms | D4 | D4 (0.400), D1 (0.167), D2 (0.167) | D4 (0.571), D1 (0.286), D2 (0.286) | D4 (0.408), D2 (0.316), D1 (0.243) | D4 (1.910), D1 (0.955), D2 (0.955) |
| data analysis | D6 | D6 (0.333), D1 (0.167), D8 (0.167) | D6 (0.500), D1 (0.286), D8 (0.286) | D6 (0.577), D1 (0.146), D8 (0.123) | D6 (2.541), D1 (0.955), D8 (0.955) |
