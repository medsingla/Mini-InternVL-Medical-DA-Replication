import json
import os
import re
import string
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

nltk.download("punkt")

def load_data(file_path):
    with open(file_path, "r") as f:
        return json.load(f)

def normalize_text(text):
    if not text:
        return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def extract_choice(pred):
    if not pred:
        return None
    pred = pred.upper()
    match = re.search(r"\b([A-F])\b", pred)
    if match:
        return match.group(1)
    return None

def calculate_accuracy(data):
    correct = 0
    total = 0
    skipped = 0

    for item in data:
        gt = item.get("ground_truth", "").strip().upper()
        pred_raw = item.get("predict", "")

        pred = extract_choice(pred_raw)

        if pred is None or gt == "":
            skipped += 1
            continue

        total += 1
        if pred == gt:
            correct += 1

    acc_extracted = correct / total if total > 0 else 0.0
    acc_strict = correct / len(data) if len(data) > 0 else 0.0

    return acc_extracted, acc_strict, correct, total, skipped

def calculate_bleu(data):
    smoothie = SmoothingFunction().method4
    scores = []

    for item in data:
        ref = normalize_text(item.get("ground_truth", ""))
        hyp = normalize_text(item.get("predict", ""))

        if not ref or not hyp:
            continue

        ref_tokens = nltk.word_tokenize(ref)
        hyp_tokens = nltk.word_tokenize(hyp)
        scores.append(sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smoothie))

    return sum(scores) / len(scores) if scores else 0.0

def calculate_rouge(data):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rL = [], [], []

    for item in data:
        ref = normalize_text(item.get("ground_truth", ""))
        hyp = normalize_text(item.get("predict", ""))

        if not ref or not hyp:
            continue

        scores = scorer.score(ref, hyp)
        r1.append(scores["rouge1"].fmeasure)
        r2.append(scores["rouge2"].fmeasure)
        rL.append(scores["rougeL"].fmeasure)

    return {
        "rouge1": sum(r1) / len(r1) if r1 else 0.0,
        "rouge2": sum(r2) / len(r2) if r2 else 0.0,
        "rougeL": sum(rL) / len(rL) if rL else 0.0,
    }

def save_metrics(metrics, output_dir):
    path = os.path.join(output_dir, "metrics_output.json")
    with open(path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {path}")

def main():
    file_path = "OmniMod/ImageFuse/ScienceQA/20251210214/result/output_checkpoint_9.json"
    output_dir = os.path.dirname(file_path)

    data = load_data(file_path)

    acc_extracted, acc_strict, correct, evaluated, skipped = calculate_accuracy(data)
    bleu = calculate_bleu(data)
    rouge = calculate_rouge(data)

    metrics = {
        "accuracy_extracted": acc_extracted,
        "accuracy_strict": acc_strict,
        "correct": correct,
        "evaluated": evaluated,
        "skipped": skipped,
        "bleu": bleu,
        "rouge1": rouge["rouge1"],
        "rouge2": rouge["rouge2"],
        "rougeL": rouge["rougeL"],
    }

    print("==== ScienceQA Evaluation ====")
    print(f"Extracted Accuracy (MCOUT-style): {acc_extracted:.4f}")
    print(f"Strict Accuracy (all samples):    {acc_strict:.4f}")
    print(f"Correct / Evaluated: {correct} / {evaluated}")
    print(f"Skipped (no letter): {skipped}")
    print(f"BLEU:   {bleu:.4f}")
    print(f"ROUGE-1:{rouge['rouge1']:.4f}")
    print(f"ROUGE-2:{rouge['rouge2']:.4f}")
    print(f"ROUGE-L:{rouge['rougeL']:.4f}")

    save_metrics(metrics, output_dir)

if __name__ == "__main__":
    main()
