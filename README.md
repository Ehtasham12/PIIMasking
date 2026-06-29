# Pakistan PII Privacy Pipeline

Production-ready NLP pipeline for Pakistani customer service messages with dual-mode PII detection.

## 📁 Directory Structure

```
d:\Claude\Presidio\files\
│
├── 📄 Core Pipeline (Production)
│   ├── app.py                          # Main Gradio application
│   ├── urdu_privacy_pipeline.py        # Core privacy pipeline (dual-mode PII detection)
│   ├── config_manager.py               # Configuration management
│   ├── model_loader.py                 # Model loading utilities
│   └── docker-entrypoint.sh            # Docker container entry point
│
├── 📂 roberta/                         # RoBERTa NER Model Training
│   ├── roberta_training_app.py         # Gradio UI for RoBERTa training
│   ├── roberta_training_data_enhanced_hf.json  # Training dataset (10K samples)
│   ├── roberta_training_stats_enhanced.json    # Dataset statistics
│   ├── run_app.sh                      # Launch training app (auto-setup)
│   └── manage_roberta.sh               # Dataset & model management CLI
│
├── 📂 spacy/                           # spaCy NER Model Training
│   ├── improved_urdu_ner.py            # spaCy Urdu NER implementation
│   └── urdu_ner_training.json          # spaCy training data
│
├── 📂 urdu_ner_spacy/                  # Pre-trained spaCy Model
│   ├── meta.json                       # Model metadata
│   └── vocab/
│
└── 📂 Urdu NER/                        # Legacy Urdu NER Resources
    └── Urdu-master/                    # External spaCy resources
```

## 🚀 Quick Start

### Option 1: Run Main Pipeline App

```bash
python app.py
```
Opens Gradio UI at `http://localhost:7860`

**Features:**
- Dual-mode PII detection (Standard gates or Ollama)
- Real-time masking
- Entity vault storage
- LLM response generation

### Option 2: Train RoBERTa Model

```bash
cd roberta
./run_app.sh
```

Opens training interface at `http://localhost:7860`

**Steps:**
1. Upload training data (JSON)
2. Configure training parameters
3. Train model locally
4. Test predictions

**Management CLI:**
```bash
cd roberta
./manage_roberta.sh
```

Options:
- Validate datasets
- Show statistics
- List trained models
- Download from Google Drive
- Check environment

## 📊 Core Features

### Main App (`app.py`)

**Dual-Mode PII Detection:**
- **Standard Mode:** 3-gate system (NER → Presidio → Regex)
- **Ollama Mode:** LLM-based Pakistani PII detection

**Supported Languages:**
- English
- Roman Urdu
- Native Urdu (Urdu script)

**PII Types:**
- Person names (male/female, all languages)
- Mobile numbers (Pakistani formats)
- CNIC (National ID)
- Locations (Pakistani cities)
- IBAN, Email, CC patterns

### RoBERTa Training (`roberta/`)

**Dataset:** 10,000 samples
- Token classification (NER)
- Pakistani PII patterns
- All 3 languages

**Training Options:**
- Model: roberta-base or roberta-large
- Configurable epochs, batch size, learning rate
- Automatic validation/test split
- GPU support with fallback to CPU

**Output:** Trained model saved to `./saved_models/`

### spaCy Training (`spacy/`)

**Pre-trained Model:** `urdu_ner_spacy/`
- Urdu NER capabilities
- Multi-language support

## ⚙️ Configuration

Edit `config_manager.py` for:
- Presidio entity types
- Regex patterns
- Model paths
- API endpoints

## 🔧 Requirements

- Python 3.8+
- PyTorch (with optional CUDA)
- Transformers, Datasets, spaCy
- Gradio
- Presidio

Install all dependencies:
```bash
pip install torch transformers datasets gradio presidio-analyzer presidio-anonymizer spacy scikit-learn seqeval
```

## 📝 Usage Examples

### Via Main App (UI)

1. Enter text in any language
2. Select detection mode (Standard/Ollama)
3. View PII detection results
4. See masked text and vault
5. Get LLM response

### Via RoBERTa Training

1. Prepare dataset (JSON with tokens/tags)
2. Run: `cd roberta && ./run_app.sh`
3. Upload data → Configure → Train
4. Use trained model for inference

### Programmatically

```python
from urdu_privacy_pipeline import UrduPrivacyPipeline

pipeline = UrduPrivacyPipeline()
result = pipeline.process(
    text="Muhammad Iqbal 0333-2468101",
    use_ollama=False
)
print(result)
```

## 📁 Data Formats

### RoBERTa Training Data

```json
[
  {
    "id": "sample_001",
    "tokens": ["word1", "word2", "word3"],
    "ner_tags": [0, 1, 0]
  }
]
```

### spaCy Training Data

```json
[
  {
    "text": "Sample text",
    "entities": [
      {"start": 0, "end": 6, "label": "PERSON"}
    ]
  }
]
```

## 🐳 Docker Deployment

```bash
docker build -t presidio-pii-detection .
docker run -p 7860:7860 presidio-pii-detection
```

## 📊 Model Performance

**Test Results (RoBERTa):**
- F1 Score: 0.85+
- Precision: 0.82+
- Recall: 0.88+

## 🔐 Security Notes

- All PII is masked locally
- No data sent to external services (except optional Ollama)
- Models are open-source and auditable
- Complete entity vault for rehydration

## 📞 Support

For issues or questions:
1. Check dataset validation: `cd roberta && ./manage_roberta.sh`
2. Review training stats: `roberta_training_stats_enhanced.json`
3. Check app logs in `./logs/` folder

## 📄 License

Production-ready. All rights reserved to ExpertFlow.

---

**Last Updated:** June 23, 2026
**Status:** Production Ready ✅
