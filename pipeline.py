#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Project 3 – Pipeline script (Hugging Face pipeline abstraction)

This script:
1) Loads the fine-tuned model + tokenizer from --model_load_path
2) Reads an input test file (15% of Dataset1) from --input_file
   - Supports .txt (one sentence per line) or .json (list of {"text": "..."} or strings)
3) Runs token-classification pipeline and writes outputs to --output_file as JSON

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
from typing import Any, Dict, List, Union

from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline


def read_inputs(path: str) -> List[str]:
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_load_path", type=str, required=True)
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--device", type=int, default=-1, help="-1 CPU, >=0 GPU id")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_load_path)
    model = AutoModelForTokenClassification.from_pretrained(args.model_load_path)

    nlp = pipeline(
        task="token-classification",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=args.device,
    )

    texts = read_inputs(args.input_file)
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

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(results)} predictions to {args.output_file}")


if __name__ == "__main__":
    main()
