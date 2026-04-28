# Experiments

## Overview

This project implements an HTTP API for the Relevant Priors challenge. The goal is to predict whether each previous patient examination should be shown to the radiologist while reading the current examination.

The API accepts a batched JSON request containing one or more cases. Each case includes one current study and multiple prior studies. For every prior study, the endpoint returns exactly one prediction with the corresponding `case_id`, `study_id`, and `predicted_is_relevant` boolean value.

## Approach

I implemented a deterministic rule-based baseline using normalized study descriptions.

The system first normalizes all study descriptions by:
- converting text to uppercase,
- removing punctuation,
- normalizing whitespace,
- extracting modality and anatomical keywords.

The model then applies a set of clinically motivated matching rules. These include:
- matching studies with the same or closely related anatomical regions,
- grouping breast imaging studies such as mammography, breast ultrasound, and tomosynthesis,
- grouping chest/rib/lung-related imaging,
- grouping renal/urinary studies with abdomen and pelvis imaging,
- grouping venous lower-extremity ultrasound studies,
- handling PET/CT skull-to-thigh studies when relevant to chest CT follow-up,
- avoiding overly broad matches using generic-word filtering.

## Local Evaluation

I evaluated the system on the public labeled split.

Public split size:
- 996 cases
- 27,614 labeled prior studies

Best local public accuracy:

```text
Accuracy: 0.9324
```

## What Worked

The rule-based approach worked well because study descriptions contain strong signals such as modality, anatomy, laterality, and procedure type.

The most useful improvements were:

- adding breast imaging normalization,
- adding renal and urinary rules,
- adding venous extremity rules,
- filtering generic shared words such as CT, WITH, WITHOUT, and CONTRAST,
- adding guard rules to avoid false positives between unrelated body regions.

The approach is also fast and deterministic. It does not rely on external LLM calls or third-party APIs, so it is unlikely to time out during private evaluation.

## What Failed

Simple keyword overlap was too broad. For example, two studies could share words like CT, WITH, or CONTRAST while referring to completely different anatomical regions. This caused false positives such as chest CT being matched to abdomen/pelvis CT.

Some cases also required careful handling of related but not identical concepts, such as breast laterality, PET/CT follow-up, and thoracic spine versus chest imaging.

## Next Improvements

Given more time, I would improve this system by training a lightweight supervised classifier on the public labeled split. Possible features include:

TF-IDF similarity between current and prior study descriptions,
modality match,
anatomical region match,
laterality match,
date difference,
rule-based category indicators.

A logistic regression, gradient boosting model, or calibrated ensemble could then be combined with the current rule-based system. I would also create a validation split to reduce overfitting to the public evaluation data and improve generalization to the hidden private split.