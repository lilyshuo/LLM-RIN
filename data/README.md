# Data preparation

Raw Yelp data and generated rationales are not included. Create one directory per benchmark:

```text
data/yelpzip/
  train.json
  val.json
  test.json

data/yelpnyc20k/
  train.json
  val.json
  test.json
```

Each file is a JSON list. Every item must contain:

```json
{
  "source_id": 123,
  "source_dataset": "YelpNYC",
  "content": "review text",
  "label": "real",
  "td_rationale": "motivational/textual-description rationale",
  "cs_rationale": "commonsense-plausibility rationale",
  "td_pred": "real",
  "cs_pred": "fake",
  "td_acc": 1,
  "cs_acc": 0
}
```

`label` must be `real` or `fake`. Rationale judgments may be `real`, `fake`, or `other`. `td_acc` and `cs_acc` indicate whether each cached LLM judgment matches the gold label.

## YelpZip

Obtain YelpZip through its original provider. Use the stratified 60/20/20 split described in the paper (split seed 42), then generate and cache both rationales before training.

## YelpNYC-20K

YelpNYC and YelpChi are not interchangeable. Verify the authorized YelpNYC source before sampling: 359,052 reviews, 160,225 users, 923 products, and 36,885 filtered reviews.

Join the official `metadata` and `reviewContent` rows by the composite key `(user_id, product_id, date)`. Joining only by user ID can assign the wrong rating, date, product, or label when one user authored multiple reviews. Create the fixed stratified 20K subset with 14,000 training, 2,000 validation, and 4,000 test examples using subset seed 20260630. Retain `source_dataset: YelpNYC` in every record.

Rationales are generated once using the templates in `prompts/` and cached in the fields shown above. Do not place API keys in this repository.
