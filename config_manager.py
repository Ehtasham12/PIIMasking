"""
Configuration Manager - Handle Ollama and NLP settings without breaking existing pipeline.
"""

from dataclasses import dataclass
from typing import Optional
import requests
import logging

logger = logging.getLogger("config_manager")

@dataclass
class OllamaConfig:
    """Ollama configuration"""
    url: str = "http://localhost:11434"
    model: str = "qwen2.5:1.5b"

    def is_connected(self) -> bool:
        """Check if Ollama is accessible"""
        try:
            response = requests.get(self.url, timeout=2)
            return response.status_code == 200
        except Exception as e:
            logger.debug(f"Ollama connection check failed: {e}")
            return False

    def test_connection(self) -> tuple:
        """Test connection and return (success, message)"""
        try:
            response = requests.get(self.url, timeout=2)
            if response.status_code == 200:
                return True, f"✅ Connected to {self.url}"
            else:
                return False, f"❌ Server returned {response.status_code}"
        except requests.exceptions.Timeout:
            return False, "❌ Connection timeout"
        except requests.exceptions.ConnectionError:
            return False, f"❌ Cannot reach {self.url}"
        except Exception as e:
            return False, f"❌ Error: {str(e)}"

@dataclass
class NLPConfig:
    """NLP configuration"""
    use_urdu_model: bool = True
    use_spacy_en: bool = True
    use_presidio: bool = True

    def get_status(self) -> str:
        """Get configuration status"""
        components = []
        if self.use_urdu_model:
            components.append("Urdu Nastaliq")
        if self.use_spacy_en:
            components.append("Spacy English")
        if self.use_presidio:
            components.append("Presidio")
        return ", ".join(components) if components else "No NLP components enabled"

@dataclass
class SystemConfig:
    """Overall system configuration"""
    detection_mode: str = "ollama"  # "ollama" or "nlp"
    ollama: OllamaConfig = None
    nlp: NLPConfig = None
    track_response_time: bool = True

    def __post_init__(self):
        if self.ollama is None:
            self.ollama = OllamaConfig()
        if self.nlp is None:
            self.nlp = NLPConfig()

    def to_dict(self) -> dict:
        """Convert config to dictionary for logging"""
        return {
            "detection_mode": self.detection_mode,
            "ollama_url": self.ollama.url if self.detection_mode == "ollama" else "N/A",
            "ollama_model": self.ollama.model if self.detection_mode == "ollama" else "N/A",
            "nlp_status": self.nlp.get_status() if self.detection_mode == "nlp" else "N/A",
            "track_response_time": self.track_response_time,
        }

# Global configuration instance
_config = SystemConfig()

def get_config() -> SystemConfig:
    """Get current system configuration"""
    global _config
    return _config

def set_detection_mode(mode: str) -> None:
    """Set detection mode: 'ollama' or 'nlp'"""
    global _config
    if mode in ("ollama", "nlp"):
        _config.detection_mode = mode
        logger.info(f"Detection mode changed to: {mode}")
    else:
        logger.warning(f"Invalid detection mode: {mode}")

def set_ollama_url(url: str) -> None:
    """Set Ollama URL"""
    global _config
    _config.ollama.url = url
    logger.info(f"Ollama URL set to: {url}")

def set_ollama_model(model: str) -> None:
    """Set Ollama model"""
    global _config
    _config.ollama.model = model
    logger.info(f"Ollama model set to: {model}")

def update_ollama_config(url: str, model: str) -> None:
    """Update both Ollama URL and model"""
    set_ollama_url(url)
    set_ollama_model(model)
