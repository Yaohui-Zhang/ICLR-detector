# Estimating LLM use in ICLR peer reviews

This repository implements distributional quantification for ICLR peer reviews.
It estimates the fraction of review sentences modified by an LLM across a
collection of reviews. An aggregate estimate cannot establish whether a
particular reviewer used an LLM.

## Run the ICLR comparison

The model parameters are included in the repository. The two review datasets
are stored as gzip archives. After cloning, run these commands once from the
repository root with Conda installed. The environment pins platform-specific
builds.

```bash
conda env create -f env.yml
conda activate MLE
python -m gzip -d data/test/ICLR2023.parquet.gz data/test/ICLR2024.parquet.gz
```

The 2023 and 2024 Parquet files already contain tokenized sentences. You can
run inference directly without downloading a spaCy model or rewriting the data.

```python
import numpy as np
from Model.model import MLE

np.random.seed(42)
model = MLE()
for year in (2023, 2024):
    estimate, half_width = model.inference(f"data/test/ICLR{year}.parquet")
    print(f"ICLR {year}: {estimate:.1f}% ± {half_width:.1f} percentage points")
```

## Interpret the output

The estimator fits a mixture of human and AI word distributions by maximum
likelihood. It resamples sentences 1,000 times and takes the 2.5th and 97.5th
percentiles of the successful fits. The reported estimate is the midpoint of
this interval.

The built-in printout uses fractions for both `Prediction` and `CI`. The
return values used above are the estimate as a percentage and the interval
half-width in percentage points.

## Prepare another collection of reviews

For raw text, install the tokenizer in the active environment:

```bash
python -m spacy download en_core_web_lg
```

Use [demo.ipynb](demo.ipynb) with the MLE environment. Set the input and
output paths before running the preprocessing cells. The notebook's example
writes back to the bundled 2023 file, so choose a separate output file to
preserve the original.

- Start with one review per row in the `all_review_text` column.
- Apply `Model.helper.tokenize_sent` to each review. Save the resulting list
  of sentences, each a list of tokens, in `inference_sentence`.
- Save the table as Parquet and pass its path to `model.inference`.

The estimator keeps sentences with more than 10 tokens and uses the distinct
words in each sentence that appear in the model vocabulary. Check that the
reference distributions in `Model/Parameters.parquet` fit your domain before
interpreting results on a new corpus.
