import json
from app import predict_relevance


def main():
    with open("relevant_priors_public.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. Build answer key from truth list
    # key = (case_id, study_id)
    truth_map = {}

    for item in data["truth"]:
        key = (item["case_id"], item["study_id"])
        truth_map[key] = item["is_relevant_to_current"]

    total = 0
    correct = 0
    missing_truth = 0
    wrong_examples = []

    # 2. Loop through cases and prior studies
    for case in data["cases"]:
        case_id = case["case_id"]
        current_desc = case["current_study"]["study_description"]

        for prior in case["prior_studies"]:
            study_id = prior["study_id"]
            prior_desc = prior["study_description"]

            key = (case_id, study_id)

            # 如果这个 prior 没有 label，就跳过
            if key not in truth_map:
                missing_truth += 1
                continue

            y_true = truth_map[key]
            y_pred = predict_relevance(current_desc, prior_desc)

            total += 1

            if y_true == y_pred:
                correct += 1
            else:
                wrong_examples.append({
                    "case_id": case_id,
                    "study_id": study_id,
                    "current": current_desc,
                    "prior": prior_desc,
                    "true": y_true,
                    "pred": y_pred
                })

    accuracy = correct / total if total > 0 else 0

    print(f"Total labeled priors: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Missing truth labels: {missing_truth}")

    print("\nWrong examples:")
    for ex in wrong_examples[:30]:
        print("CASE:", ex["case_id"])
        print("STUDY:", ex["study_id"])
        print("CURRENT:", ex["current"])
        print("PRIOR:", ex["prior"])
        print("TRUE:", ex["true"], "PRED:", ex["pred"])
        print("-" * 80)


if __name__ == "__main__":
    main()