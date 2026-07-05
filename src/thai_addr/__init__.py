"""Thai address detection (NER / BIO token classification) library.

This package is intentionally structured so the "data" side (generator,
negatives, geo_data, dataset, tokenize_align, censor) can be imported and
unit-tested without any heavy ML dependency (torch/transformers) installed.
Modules that need torch/transformers (model, train, evaluate, infer) import
those libraries lazily inside functions.
"""

__version__ = "0.1.0"
