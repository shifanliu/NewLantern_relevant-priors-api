# Relevant Priors API

This project implements an HTTP API for predicting whether prior patient examinations should be shown to a radiologist while reading the current examination.

## Run locally

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

## Endpoint

```bash
POST /predict
```

## Example Response

```bash
{
  "predictions": [
    {
      "case_id": "1001016",
      "study_id": "2453245",
      "predicted_is_relevant": true
    }
  ]
}
```

## Approach

The current implementation uses a deterministic rule-based baseline. It normalizes study descriptions, extracts modality and anatomical keywords, and predicts relevance based on body-part overlap, related anatomical regions, and shared modality/description tokens.