# Preprocessing rules

This document describes the text preprocessing implemented in `code/bert_snn_pipeline.py`.

## Sequence of operations

1. Text is converted to lowercase.
2. Four predefined lexical replacements are applied (see `config/lexical_replacements.csv`).
3. Negation is handled with a three-token forward scope. The negation terms are listed in `config/negation_terms.txt`. Tokens within the active scope receive the suffix `_neg`. Punctuation and brackets terminate the scope.
4. Text is reduced to Turkish alphabetic tokens and optional `_neg` suffixes. This token extraction removes punctuation and numerical values.
5. A study-specific stop-word list is applied (see `config/stopwords.txt`). Negated tokens are retained even when their base form appears in the stop-word list.
6. The resulting text is tokenized with `dbmdz/bert-base-turkish-cased`, truncated/padded to a maximum length of 128 tokens.

## Important note

The repository documents the preprocessing actually implemented in the study code. It does not claim that removal of numerical values is universally optimal for pediatric clinical NLP. Clinically meaningful numerical information may be lost by this rule and should be evaluated in future work.
