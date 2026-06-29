"""
Model Loader - Load NLP models on demand without breaking existing pipeline.
"""

import logging
from typing import Optional, Dict

logger = logging.getLogger("model_loader")

# Cache loaded models
_model_cache: Dict[str, any] = {}

def load_urdu_model():
    """Load trained Urdu Nastaliq model"""
    if "urdu_model" in _model_cache:
        logger.debug("Urdu model already loaded from cache")
        return _model_cache["urdu_model"]

    try:
        import spacy
        model_path = "d:\\Claude\\Presidio\\files\\urdu_ner_spacy"
        nlp = spacy.load(model_path)
        _model_cache["urdu_model"] = nlp
        logger.info(f"✅ Loaded Urdu Nastaliq model from {model_path}")
        return nlp
    except Exception as e:
        logger.error(f"❌ Failed to load Urdu model: {e}")
        return None

def load_spacy_english():
    """Load Spacy English model"""
    if "spacy_en" in _model_cache:
        logger.debug("Spacy English model already loaded from cache")
        return _model_cache["spacy_en"]

    try:
        import spacy
        # Use the blank English model for lightweight loading
        nlp = spacy.blank("en")
        _model_cache["spacy_en"] = nlp
        logger.info("✅ Loaded Spacy English (blank) model")
        return nlp
    except Exception as e:
        logger.error(f"❌ Failed to load Spacy English model: {e}")
        return None

def get_model_info() -> Dict[str, str]:
    """Get information about loaded models"""
    info = {}

    # Check Urdu model
    if "urdu_model" in _model_cache:
        info["urdu_nastaliq"] = "✅ Loaded"
    else:
        info["urdu_nastaliq"] = "⚠️ Not loaded (will load on demand)"

    # Check Spacy English model
    if "spacy_en" in _model_cache:
        info["spacy_english"] = "✅ Loaded"
    else:
        info["spacy_english"] = "⚠️ Not loaded (will load on demand)"

    return info

def clear_cache():
    """Clear model cache"""
    global _model_cache
    _model_cache.clear()
    logger.info("Model cache cleared")

def preload_all_models():
    """Preload all NLP models for better performance"""
    logger.info("Preloading all NLP models...")
    load_urdu_model()
    load_spacy_english()
    logger.info("Model preloading complete")
