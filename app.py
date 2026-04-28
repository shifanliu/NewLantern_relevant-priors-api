from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import re

app = FastAPI()

BODY_PARTS = [
    "BRAIN", "HEAD", "CHEST", "ABDOMEN", "ABD", "PELVIS", "PLV",
    "SPINE", "CERVICAL", "THORACIC", "LUMBAR",
    "NECK", "KNEE", "SHOULDER", "HIP", "ANKLE",
    "FOOT", "HAND", "WRIST", "ELBOW", "FINGER",
    "LIVER", "HEART", "LUNG", "BREAST",
    "RIB", "RIBS",
    "KIDNEY", "KIDNEYS", "RENAL", "BLADDER"
]

MODALITIES = [
    "MRI", "MR", "CT", "XR", "X-RAY", "ULTRASOUND", "US",
    "PET", "NM", "SPECT",
    "MAM", "MAMMO", "MAMMOGRAPHY", "MAMMOGRAM"
]

GENERIC_WORDS = {
    "CT", "MRI", "MR", "XR", "US",
    "WITH", "WITHOUT", "W", "WO", "CON", "CNTRST", "CONTRAST",
    "AND", "OR", "THE", "OF", "VIEW", "VIEWS",
    "FRONTAL", "LATERAL", "LATRL", "PA"
}

class Study(BaseModel):
    study_id: str
    study_description: str
    study_date: str


class Case(BaseModel):
    case_id: str
    patient_id: str
    patient_name: str
    current_study: Study
    prior_studies: List[Study]


class RequestData(BaseModel):
    challenge_id: str
    schema_version: int
    generated_at: str
    cases: List[Case]

def normalize(text: str) -> str:
    text = text.upper()
    text = re.sub(r"[^A-Z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_keywords(text: str, keywords: List[str]):
    text = normalize(text)
    return {kw for kw in keywords if kw in text}

def extract_laterality(text: str):
    text = normalize(text)
    
    right_terms = [" RT", " RIGHT"]
    left_terms = [" LT", " LEFT"]

    has_right = any(term in f" {text} " for term in right_terms)
    has_left = any(term in f" {text} " for term in left_terms)

    if has_right and not has_left:
        return "RIGHT"
    if has_left and not has_right:
        return "LEFT"
    if has_right and has_left:
        return "BILATERAL"

    if "BILAT" in text or "BILATERAL" in text or " BI " in f" {text} ":
        return "BILATERAL"

    return None

def is_breast_imaging(text: str) -> bool:
    text = normalize(text)
    padded = f" {text} "

    strong_terms = [
        "MAM",
        "MAMMO",
        "MAMMOGRAPHY",
        "MAMMOGRAM",
        "BREAST"
    ]

    breast_ultrasound_patterns = [
        "ULTRASOUND LT DIAG TARGET",
        "ULTRASOUND RT DIAG TARGET",
        "ULTRASOUND BILAT SCREEN COMP",
        "ULTRASOUND BILAT DIAG COMP",
        "ULTRASOUND BILATERAL",
        "US BREAST",
        "SCREENING BREAST ULTRASOUND"
    ]

    screening_terms = [
        "STANDARD SCREENING COMBO",
        "DIGITAL SCREENER",
        "SCREENER W CAD",
        "SCREENING COMBO"
    ]

    if any(term in text for term in strong_terms):
        return True

    if any(term in text for term in breast_ultrasound_patterns):
        return True

    if any(term in text for term in screening_terms):
        return True

    return False

def is_chest_related(text: str) -> bool:
    text = normalize(text)

    chest_terms = [
        "CHEST", "RIB", "RIBS", "LUNG"
    ]

    return any(term in text for term in chest_terms)

def is_cardiac_imaging(text: str) -> bool:
    text = normalize(text)

    cardiac_terms = [
        "ECHO", "ECHOCARDIOGRAM", "TRANSESOPHAGEAL",
        "MYO", "MYOCARDIAL", "PERF", "PERFUSION",
        "SPECT", "CORONARY", "CARDIAC", "HEART",
        "CALC", "CALCIUM", "CTA CORONARY"
    ]

    return any(term in text for term in cardiac_terms)

def is_renal_urinary(text: str) -> bool:
    text = normalize(text)

    renal_terms = [
        "KIDNEY", "KIDNEYS", "RENAL", "BLADDER",
        "URETER", "URETERS", "URINARY", "REN", "COLIC"
    ]

    return any(term in text for term in renal_terms)

def is_spine_related(text: str) -> bool:
    text = normalize(text)

    spine_terms = [
        "SPINE", "CERVICAL", "THORACIC SPINE", "LUMBAR"
    ]

    return any(term in text for term in spine_terms)

def is_venous_extremity(text: str) -> bool:
    text = normalize(text)

    venous_terms = [
        "VENOUS", "DOPPLER", "DOP", "VEIN"
    ]

    extremity_terms = [
        "LEG", "LE ", "LOWER EXTREMITY", "EXTREMITY"
    ]

    has_venous = any(term in text for term in venous_terms)
    has_extremity = any(term in text for term in extremity_terms)

    if has_venous and has_extremity:
        return True

    # Some priors are simply named "Venous"
    if text == "VENOUS":
        return True

    return False

def is_pet_whole_body(text: str) -> bool:
    text = normalize(text)
    return (
        "PET" in text
        and (
            "SKULL" in text
            or "THIGH" in text
            or "F18" in text
            or "FDG" in text
            or "PIFLU" in text
        )
    )

def predict_relevance(current_desc: str, prior_desc: str) -> bool:
    current = normalize(current_desc)
    prior = normalize(prior_desc)

    current_body = extract_keywords(current, BODY_PARTS)
    prior_body = extract_keywords(prior, BODY_PARTS)

    current_modality = extract_keywords(current, MODALITIES)
    prior_modality = extract_keywords(prior, MODALITIES)

    current_lat = extract_laterality(current)
    prior_lat = extract_laterality(prior)

    # Guard: chest/rib should not match spine studies
    if is_chest_related(current) and is_spine_related(prior):
        return False

    if is_chest_related(prior) and is_spine_related(current):
        return False
    
    # PET/CT skull-to-thigh is often relevant to chest CT in oncology follow-up
    if is_chest_related(current) and is_pet_whole_body(prior):
        return True

    if is_chest_related(prior) and is_pet_whole_body(current):
        return True

    # Rule 0: breast imaging group
    if is_breast_imaging(current) and is_breast_imaging(prior):
        if current_lat in ["LEFT", "RIGHT"] and prior_lat in ["LEFT", "RIGHT"]:
            if current_lat != prior_lat:
                return False
        return True

    # Rule 1: venous lower-extremity group
    if is_venous_extremity(current) and is_venous_extremity(prior):
        return True

    # Rule 2: cardiac imaging group only when both are cardiac
    if is_cardiac_imaging(current) and is_cardiac_imaging(prior):
        return True

    # Rule 3: chest/ribs/lung group
    if is_chest_related(current) and is_chest_related(prior):
        return True

    # Rule 4: renal/urinary and abdomen/pelvis
    if is_renal_urinary(current) and (
        is_renal_urinary(prior)
        or "ABDOMEN" in prior_body
        or "ABD" in prior_body
        or "PELVIS" in prior_body
        or "PLV" in prior_body
    ):
        return True

    if is_renal_urinary(prior) and (
        is_renal_urinary(current)
        or "ABDOMEN" in current_body
        or "ABD" in current_body
        or "PELVIS" in current_body
        or "PLV" in current_body
    ):
        return True

    # Rule 5: same body part
    if current_body and prior_body and current_body.intersection(prior_body):
        return True

    # Rule 6: brain and head are clinically close
    if ("BRAIN" in current_body and "HEAD" in prior_body) or \
       ("HEAD" in current_body and "BRAIN" in prior_body):
        return True

    # Rule 7: abdomen and pelvis are often read together
    if ("ABDOMEN" in current_body and "PELVIS" in prior_body) or \
       ("PELVIS" in current_body and "ABDOMEN" in prior_body):
        return True

    # Rule 8: same modality and overlapping description
    current_words = set(current.split())
    prior_words = set(prior.split())
    shared_words = current_words.intersection(prior_words)

    meaningful_shared_words = shared_words - GENERIC_WORDS
    if current_modality.intersection(prior_modality) and len(meaningful_shared_words) >= 2:
        return True

    return False

@app.get("/")
def home():
    return {"message": "Relevant Priors API is running"}


@app.post("/predict")
def predict(data: RequestData):
    predictions = []

    for case in data.cases:
        for prior in case.prior_studies:
            predictions.append({
                "case_id": case.case_id,
                "study_id": prior.study_id,
                "predicted_is_relevant": predict_relevance(
                    case.current_study.study_description,
                    prior.study_description
                )
            })

    return {"predictions": predictions}