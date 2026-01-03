# COMP451 Project#3 – NER (Transformers)

Named Entity Recognition (NER) system using Hugging Face Transformers and DistilBERT.

## Project Structure

- `train.py`: Fine-tunes a transformer model for NER and saves the model.
- `pipeline.py`: Loads the trained model and runs Hugging Face `pipeline()` on test inputs.
- `run.sh`: Main script that runs training then inference using relative paths.
- `extract_dataset.py`: Utility script to prepare datasets from Project#2 data.

## Requirements

```bash
pip install torch transformers datasets evaluate seqeval accelerate numpy
```

## Usage

### Quick Start

```bash
bash run.sh
```

This will:
1. Train the model on `data/train_merged.json`
2. Save the model to `models/ner_model/`
3. Run inference on `data/test_15pct_dataset1.txt`
4. Save predictions to `outputs/predictions.json`

### Manual Execution

**Training:**
```bash
python3 train.py \
  --model_save_path "models/ner_model" \
  --dataset_path "data/train_merged.json" \
  --num_train_epoch "3"
```

**Inference:**
```bash
python3 pipeline.py \
  --model_load_path "models/ner_model" \
  --input_file "data/test_15pct_dataset1.txt" \
  --output_file "outputs/predictions.json"
```

## Data Format

### Training Data (`data/train_merged.json`)

Can be either:

1. **Token-level JSON:**
```json
{"tokens": ["John", "lives", "in", "Paris", "."], 
 "ner_tags": ["B-PER", "O", "O", "B-LOC", "O"]}
```

2. **Text-level JSON:**
```json
{"text": "John lives in Paris.", 
 "ground_truth": {"Person": ["John"], "Location": ["Paris"], 
                  "Organization": [], "Time": [], "Currency": []}}
```

### Test Input (`data/test_15pct_dataset1.txt`)

One sentence per line:
```
Microsoft reported quarterly earnings of $20 billion.
Apple CEO Tim Cook announced new products.
```

## Outputs

- **Model:** Saved under `models/ner_model/`
- **Predictions:** JSON file at `outputs/predictions.json`

### Prediction Format

```json
[
  {
    "text": "Microsoft reported $20 billion earnings.",
    "entities": [
      {"entity_group": "ORG", "word": "Microsoft", 
       "start": 0, "end": 9, "score": 0.78},
      {"entity_group": "MONEY", "word": "$20 billion", 
       "start": 20, "end": 32, "score": 0.90}
    ]
  }
]
```

## Model Performance

- **F1 Score:** 0.75 (75%)
- **Precision:** 0.75
- **Recall:** 0.75
- **Accuracy:** 0.917 (91.7%)

## Entity Types

- **PER** - Person
- **LOC** - Location
- **ORG** - Organization
- **TIME** - Time expressions
- **MONEY** - Currency amounts

## Notes

- Uses relative paths as required by the assignment
- Supports Dataset1 (85%) + Dataset2 merging if available
- Model: DistilBERT-base-cased
- Training: 3 epochs, batch size 8, learning rate 5e-5
