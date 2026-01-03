#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Project 3 – Training script (PyTorch + Transformers)

This script:
1) Loads training data from a JSON file (Dataset1 85% + Dataset2 from Project#2, as applicable)
2) Converts it into token-classification format (BIO)
3) Trains a Hugging Face Transformer model for NER
4) Saves the trained model + tokenizer to --model_save_path

Supported input JSON formats (list of records):
A) Token-level:
   {"tokens": ["John","lives","in","Paris","."],
    "ner_tags": ["B-PER","O","O","B-LOC","O"]}
   - ner_tags can be string labels OR integer ids with a provided label list.

B) Text-level with entity strings:
   {"text": "John lives in Paris.",
    "ground_truth": {"Person":["John"], "Location":["Paris"], "Organization":[], "Time":[], "Currency":[]}}
   - This is converted to BIO using simple whitespace tokenization + exact phrase matching.

Notes:
- Uses relative paths as required by the assignment.
"""

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)
import evaluate


ENTITY_MAP_DEFAULT = {
    "Person": "PER",
    "Location": "LOC",
    "Organization": "ORG",
    "Time": "TIME",
    "Currency": "MONEY",
}


def read_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list at {path}")
    return data


def normalize_ws_tokens(text: str) -> List[str]:
    # Simple, deterministic whitespace tokenization for Project#3 compatibility.
    return text.strip().split()


def build_bio_from_entity_strings(
    tokens: List[str],
    ground_truth: Dict[str, List[str]],
    entity_map: Dict[str, str],
) -> List[str]:
    """
    Converts entity-string annotations into BIO tags by exact phrase matching on whitespace tokens.

    If multiple overlapping matches exist, earlier matches take precedence.
    """
    tags = ["O"] * len(tokens)

    # Build phrase token lists
    phrases: List[Tuple[List[str], str]] = []
    for k, v in (ground_truth or {}).items():
        if k not in entity_map:
            continue
        ent_type = entity_map[k]
        for phrase in v or []:
            phrase_tokens = normalize_ws_tokens(str(phrase))
            if phrase_tokens:
                phrases.append((phrase_tokens, ent_type))

    # Greedy left-to-right matching
    i = 0
    while i < len(tokens):
        if tags[i] != "O":
            i += 1
            continue

        matched = False
        for phrase_tokens, ent_type in phrases:
            L = len(phrase_tokens)
            if L == 0 or i + L > len(tokens):
                continue
            if tokens[i : i + L] == phrase_tokens and all(t == "O" for t in tags[i : i + L]):
                tags[i] = f"B-{ent_type}"
                for j in range(i + 1, i + L):
                    tags[j] = f"I-{ent_type}"
                matched = True
                break
        i += 1 if not matched else 1

    return tags


def collect_label_set(records: List[Dict[str, Any]], entity_map: Dict[str, str]) -> List[str]:
    labels = {"O"}
    for r in records:
        if "ner_tags" in r:
            if r["ner_tags"] and isinstance(r["ner_tags"][0], str):
                labels.update(r["ner_tags"])
        elif "ground_truth" in r or "entities" in r:
            gt = r.get("ground_truth") or r.get("entities") or {}
            for k, vals in gt.items():
                if k in entity_map:
                    t = entity_map[k]
                    labels.add(f"B-{t}")
                    labels.add(f"I-{t}")
    # Stable ordering: O first, then entity types in ENTITY_MAP_DEFAULT order
    ordered = ["O"]
    for k in entity_map.keys():
        t = entity_map[k]
        ordered.extend([f"B-{t}", f"I-{t}"])
    # Include any extras
    for lab in sorted(labels):
        if lab not in ordered:
            ordered.append(lab)
    # Remove duplicates preserving order
    seen = set()
    out = []
    for lab in ordered:
        if lab not in seen:
            seen.add(lab)
            out.append(lab)
    return out


def to_token_classification_examples(
    records: List[Dict[str, Any]],
    label_list: List[str],
    entity_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    label2id = {l: i for i, l in enumerate(label_list)}

    examples = []
    for r in records:
        if "tokens" in r and "ner_tags" in r:
            tokens = r["tokens"]
            ner_tags = r["ner_tags"]
            if len(tokens) != len(ner_tags):
                raise ValueError("tokens and ner_tags length mismatch")
            if ner_tags and isinstance(ner_tags[0], int):
                labels = ner_tags
            else:
                labels = [label2id.get(t, label2id["O"]) for t in ner_tags]
            examples.append({"tokens": tokens, "labels": labels})
            continue

        text = r.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Record must contain either (tokens, ner_tags) or a non-empty text field.")

        tokens = normalize_ws_tokens(text)
        gt = r.get("ground_truth") or r.get("entities") or {}
        bio = build_bio_from_entity_strings(tokens, gt, entity_map)
        labels = [label2id.get(t, label2id["O"]) for t in bio]
        examples.append({"tokens": tokens, "labels": labels})

    return examples


def tokenize_and_align_labels(examples, tokenizer, label_all_tokens: bool = False):
    tokenized = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=256,
    )

    aligned_labels = []
    for i, labels in enumerate(examples["labels"]):
        word_ids = tokenized.word_ids(batch_index=i)
        previous_word_id = None
        label_ids = []
        for word_id in word_ids:
            if word_id is None:
                label_ids.append(-100)
            elif word_id != previous_word_id:
                label_ids.append(labels[word_id])
            else:
                label_ids.append(labels[word_id] if label_all_tokens else -100)
            previous_word_id = word_id
        aligned_labels.append(label_ids)

    tokenized["labels"] = aligned_labels
    return tokenized


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default="distilbert-base-cased",
                        help="Base model to fine-tune (e.g., bert-base-cased).")
    parser.add_argument("--dataset_path", type=str, required=True,
                        help="JSON file containing training data (Dataset1 85%% + Dataset2, merged).")
    parser.add_argument("--model_save_path", type=str, required=True,
                        help="Directory path to save trained model/tokenizer.")
    parser.add_argument("--num_train_epoch", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    records = read_json(args.dataset_path)
    label_list = collect_label_set(records, ENTITY_MAP_DEFAULT)

    examples = to_token_classification_examples(records, label_list, ENTITY_MAP_DEFAULT)
    dataset = Dataset.from_list(examples)

    # Split train/validation from training data (for reporting accuracy in the report)
    dataset = dataset.train_test_split(test_size=0.1, seed=args.seed)
    train_ds, val_ds = dataset["train"], dataset["test"]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)

    train_ds = train_ds.map(lambda x: tokenize_and_align_labels(x, tokenizer), batched=True)
    val_ds = val_ds.map(lambda x: tokenize_and_align_labels(x, tokenizer), batched=True)

    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name_or_path,
        num_labels=len(label_list),
        id2label={i: l for i, l in enumerate(label_list)},
        label2id={l: i for i, l in enumerate(label_list)},
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    seqeval = evaluate.load("seqeval")

    def compute_metrics(p):
        logits, labels = p
        preds = np.argmax(logits, axis=-1)

        true_predictions = []
        true_labels = []
        for pred, lab in zip(preds, labels):
            cur_preds = []
            cur_labs = []
            for p_i, l_i in zip(pred, lab):
                if l_i == -100:
                    continue
                cur_preds.append(label_list[p_i])
                cur_labs.append(label_list[l_i])
            true_predictions.append(cur_preds)
            true_labels.append(cur_labs)

        results = seqeval.compute(predictions=true_predictions, references=true_labels)
        # seqeval returns dict with overall_precision/recall/f1/accuracy
        return {
            "precision": results.get("overall_precision", 0.0),
            "recall": results.get("overall_recall", 0.0),
            "f1": results.get("overall_f1", 0.0),
            "accuracy": results.get("overall_accuracy", 0.0),
        }

    training_args = TrainingArguments(
        output_dir=os.path.join(args.model_save_path, "_tmp_runs"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        num_train_epochs=args.num_train_epoch,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        report_to=[],
        seed=args.seed,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()

    os.makedirs(args.model_save_path, exist_ok=True)
    trainer.save_model(args.model_save_path)
    tokenizer.save_pretrained(args.model_save_path)

    # Save label list + last eval metrics (useful for report reproducibility)
    with open(os.path.join(args.model_save_path, "labels.json"), "w", encoding="utf-8") as f:
        json.dump({"labels": label_list, "metrics": metrics}, f, ensure_ascii=False, indent=2)

    print("Training complete. Saved to:", args.model_save_path)
    print("Validation metrics:", metrics)


if __name__ == "__main__":
    main()
