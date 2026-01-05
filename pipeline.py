#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Project 3 – Pipeline script (Hugging Face pipeline abstraction)

This script:
1) Loads the fine-tuned model + tokenizer from --model_load_path
2) Reads an input test file (15% of Dataset1) from --input_file
   - Supports .txt (one sentence per line) or .json (list of {"text": "..."} or strings)
3) Runs token-classification pipeline and writes outputs to --output_file as JSON
4) Optionally evaluates against gold labels if --gold_labels_file is provided

Output JSON structure:
[
  {
    "text": "...",
    "entities": [
      {"entity_group": "PER", "word": "John", "start": 0, "end": 4, "score": 0.99},
      ...
    ]
  },
  ...
]
"""

import argparse
import json
import os
from typing import Any, Dict, List, Set, Union

from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline


# Entity type mapping (model output -> ground truth format)
ENTITY_MAP_REVERSE = {
    "PER": "Person",
    "LOC": "Location",
    "ORG": "Organization",
    "TIME": "Time",
    "MONEY": "Currency",
}


def read_inputs(path: str) -> List[str]:
    """Read input texts from .txt or .json file."""
    if path.lower().endswith(".txt"):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = [ln.strip() for ln in f.readlines()]
        return [ln for ln in lines if ln]
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            out = []
            for item in data:
                if isinstance(item, str):
                    out.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    out.append(item["text"])
            return [t for t in out if t and t.strip()]
        raise ValueError("JSON input must be a list.")
    raise ValueError("Input file must be .txt or .json")


def read_gold_labels(path: str) -> List[Dict]:
    """Read gold labels from labeled JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Gold labels file must be a JSON list")
    return data


def extract_entities_from_predictions(entities: List[Dict]) -> Dict[str, Set[str]]:
    """Extract entity sets from pipeline predictions."""
    result = {
        "Person": set(),
        "Location": set(),
        "Organization": set(),
        "Time": set(),
        "Currency": set(),
    }
    for ent in entities:
        entity_type = ent.get("entity_group", "")
        word = ent.get("word", "").strip()
        if entity_type in ENTITY_MAP_REVERSE and word:
            category = ENTITY_MAP_REVERSE[entity_type]
            result[category].add(word.lower())
    return result


def extract_entities_from_gold(ground_truth: Dict) -> Dict[str, Set[str]]:
    """Extract entity sets from gold labels."""
    result = {
        "Person": set(),
        "Location": set(),
        "Organization": set(),
        "Time": set(),
        "Currency": set(),
    }
    for category in result.keys():
        entities = ground_truth.get(category, [])
        for ent in entities:
            if ent:
                result[category].add(str(ent).lower())
    return result


def partial_match(pred_str: str, gold_str: str) -> bool:
    """Check if prediction partially matches gold (substring match)."""
    pred_str = pred_str.lower().strip()
    gold_str = gold_str.lower().strip()
    return pred_str in gold_str or gold_str in pred_str


def compute_metrics(predictions: List[Dict], gold_labels: List[Dict]) -> Dict[str, Any]:
    """
    Compute precision, recall, F1, and accuracy on test data.
    Computes both strict (exact match) and partial (substring match) metrics.
    """
    # Strict matching counters
    strict_tp, strict_fp, strict_fn = 0, 0, 0
    # Partial matching counters
    partial_tp, partial_fp, partial_fn = 0, 0, 0
    
    # Build a mapping from text to gold labels
    gold_by_text = {}
    for item in gold_labels:
        text = item.get("text", "").strip()
        gold_by_text[text] = item.get("ground_truth", {})
    
    for pred_item in predictions:
        text = pred_item.get("text", "").strip()
        pred_entities = extract_entities_from_predictions(pred_item.get("entities", []))
        
        # Find matching gold label
        gold_gt = gold_by_text.get(text, {})
        gold_entities = extract_entities_from_gold(gold_gt)
        
        # Compare per category
        for category in ["Person", "Location", "Organization", "Time", "Currency"]:
            pred_set = pred_entities[category]
            gold_set = gold_entities[category]
            
            # Strict matching: exact string match
            strict_tp += len(pred_set & gold_set)
            strict_fp += len(pred_set - gold_set)
            strict_fn += len(gold_set - pred_set)
            
            # Partial matching: substring match
            matched_preds = set()
            matched_golds = set()
            for pred in pred_set:
                for gold in gold_set:
                    if partial_match(pred, gold):
                        matched_preds.add(pred)
                        matched_golds.add(gold)
            
            partial_tp += len(matched_golds)
            partial_fp += len(pred_set) - len(matched_preds)
            partial_fn += len(gold_set) - len(matched_golds)
    
    # Compute strict metrics
    s_precision = strict_tp / (strict_tp + strict_fp) if (strict_tp + strict_fp) > 0 else 0.0
    s_recall = strict_tp / (strict_tp + strict_fn) if (strict_tp + strict_fn) > 0 else 0.0
    s_f1 = 2 * s_precision * s_recall / (s_precision + s_recall) if (s_precision + s_recall) > 0 else 0.0
    
    # Compute partial metrics
    p_precision = partial_tp / (partial_tp + partial_fp) if (partial_tp + partial_fp) > 0 else 0.0
    p_recall = partial_tp / (partial_tp + partial_fn) if (partial_tp + partial_fn) > 0 else 0.0
    p_f1 = 2 * p_precision * p_recall / (p_precision + p_recall) if (p_precision + p_recall) > 0 else 0.0
    
    return {
        "strict": {
            "precision": s_precision,
            "recall": s_recall,
            "f1": s_f1,
            "true_positives": strict_tp,
            "false_positives": strict_fp,
            "false_negatives": strict_fn,
        },
        "partial": {
            "precision": p_precision,
            "recall": p_recall,
            "f1": p_f1,
            "true_positives": partial_tp,
            "false_positives": partial_fp,
            "false_negatives": partial_fn,
        }
    }


def main():
    parser = argparse.ArgumentParser(description="NER Pipeline with optional evaluation")
    parser.add_argument("--model_load_path", type=str, required=True,
                        help="Path to the trained model directory")
    parser.add_argument("--input_file", type=str, required=True,
                        help="Input file (.txt or .json) with test sentences")
    parser.add_argument("--output_file", type=str, required=True,
                        help="Output file for predictions (JSON)")
    parser.add_argument("--gold_labels_file", type=str, default=None,
                        help="Optional: JSON file with gold labels for evaluation")
    parser.add_argument("--device", type=int, default=-1,
                        help="-1 for CPU, >=0 for GPU id")
    args = parser.parse_args()

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_load_path)
    model = AutoModelForTokenClassification.from_pretrained(args.model_load_path)

    nlp = pipeline(
        task="token-classification",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=args.device,
    )

    # Read input texts
    texts = read_inputs(args.input_file)
    
    # Run inference
    results = []
    for t in texts:
        ents = nlp(t)
        # Convert numpy types to Python native types for JSON serialization
        cleaned_ents = []
        for ent in ents:
            cleaned_ent = {}
            for k, v in ent.items():
                if hasattr(v, 'item'):  # numpy scalar
                    cleaned_ent[k] = float(v.item())
                else:
                    cleaned_ent[k] = v
            cleaned_ents.append(cleaned_ent)
        results.append({"text": t, "entities": cleaned_ents})

    # Save predictions
    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(results)} predictions to {args.output_file}")

    # Evaluate against gold labels if provided
    if args.gold_labels_file:
        print("\n" + "=" * 60)
        print("EVALUATION ON TEST DATA (15% Dataset1)")
        print("=" * 60)
        
        gold_labels = read_gold_labels(args.gold_labels_file)
        metrics = compute_metrics(results, gold_labels)
        
        # Strict matching (exact entity match)
        s = metrics["strict"]
        print(f"\n[STRICT MATCHING] (Exact entity string match)")
        print(f"  Precision: {s['precision']:.4f} ({s['precision']*100:.2f}%)")
        print(f"  Recall:    {s['recall']:.4f} ({s['recall']*100:.2f}%)")
        print(f"  F1 Score:  {s['f1']:.4f} ({s['f1']*100:.2f}%)")
        print(f"  TP: {s['true_positives']}, FP: {s['false_positives']}, FN: {s['false_negatives']}")
        
        # Partial matching (substring match)
        p = metrics["partial"]
        print(f"\n[PARTIAL MATCHING] (Substring/overlap match)")
        print(f"  Precision: {p['precision']:.4f} ({p['precision']*100:.2f}%)")
        print(f"  Recall:    {p['recall']:.4f} ({p['recall']*100:.2f}%)")
        print(f"  F1 Score:  {p['f1']:.4f} ({p['f1']*100:.2f}%)")
        print(f"  TP: {p['true_positives']}, FP: {p['false_positives']}, FN: {p['false_negatives']}")
        
        print("=" * 60)
        
        # Save metrics to file
        metrics_file = args.output_file.replace(".json", "_metrics.json")
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics saved to {metrics_file}")


if __name__ == "__main__":
    main()
