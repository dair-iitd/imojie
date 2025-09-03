"""
Shared pytest fixtures for the testing suite.

This file contains common fixtures that can be used across all test modules.
"""

import os
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, Generator, List
import pytest
import torch
import numpy as np
from unittest.mock import MagicMock, patch


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """
    Create a temporary directory for testing.
    
    Yields:
        Path: Path to temporary directory
    """
    temp_path = Path(tempfile.mkdtemp())
    try:
        yield temp_path
    finally:
        shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def sample_text_file(temp_dir: Path) -> Path:
    """
    Create a sample text file for testing.
    
    Args:
        temp_dir: Temporary directory fixture
        
    Returns:
        Path: Path to the created sample text file
    """
    file_path = temp_dir / "sample.txt"
    content = "This is a sample text file for testing.\nIt has multiple lines.\n"
    file_path.write_text(content)
    return file_path


@pytest.fixture
def sample_json_data() -> Dict[str, Any]:
    """
    Provide sample JSON data structure for testing.
    
    Returns:
        Dict: Sample JSON data
    """
    return {
        "sentences": [
            {
                "text": "John loves Mary.",
                "extractions": [
                    {
                        "arg1": "John",
                        "relation": "loves", 
                        "arg2": "Mary"
                    }
                ]
            },
            {
                "text": "The cat is sleeping on the mat.",
                "extractions": [
                    {
                        "arg1": "The cat",
                        "relation": "is sleeping on",
                        "arg2": "the mat"
                    }
                ]
            }
        ]
    }


@pytest.fixture
def mock_model_config() -> Dict[str, Any]:
    """
    Provide a mock model configuration for testing.
    
    Returns:
        Dict: Mock model configuration
    """
    return {
        "model": {
            "type": "copy_seq2seq_bahdanu",
            "encoder": {
                "type": "lstm",
                "input_size": 100,
                "hidden_size": 256,
                "num_layers": 2,
                "dropout": 0.1
            },
            "decoder": {
                "type": "lstm", 
                "input_size": 100,
                "hidden_size": 256,
                "num_layers": 2,
                "dropout": 0.1
            }
        },
        "dataset_reader": {
            "type": "copy_seq2multiseq",
            "max_tokens": 512
        },
        "data_loader": {
            "batch_size": 32,
            "shuffle": true
        },
        "trainer": {
            "num_epochs": 10,
            "optimizer": "adam",
            "learning_rate": 0.001
        }
    }


@pytest.fixture
def mock_torch_device() -> str:
    """
    Provide a consistent torch device for testing.
    
    Returns:
        str: Device string ("cpu" or "cuda:0")
    """
    return "cuda:0" if torch.cuda.is_available() else "cpu"


@pytest.fixture
def mock_tensor_data() -> Dict[str, torch.Tensor]:
    """
    Provide mock tensor data for testing neural network components.
    
    Returns:
        Dict: Dictionary containing various mock tensors
    """
    batch_size = 2
    seq_len = 10
    hidden_size = 128
    vocab_size = 1000
    
    return {
        "input_ids": torch.randint(0, vocab_size, (batch_size, seq_len)),
        "attention_mask": torch.ones(batch_size, seq_len),
        "hidden_states": torch.randn(batch_size, seq_len, hidden_size),
        "labels": torch.randint(0, vocab_size, (batch_size, seq_len)),
        "embeddings": torch.randn(batch_size, seq_len, hidden_size)
    }


@pytest.fixture
def mock_vocabulary() -> MagicMock:
    """
    Provide a mock vocabulary object for testing.
    
    Returns:
        MagicMock: Mock vocabulary with common methods
    """
    vocab = MagicMock()
    vocab.get_token_index.return_value = 1
    vocab.get_token_from_index.return_value = "word"
    vocab.get_vocab_size.return_value = 1000
    vocab._padding_token = "<pad>"
    vocab._oov_token = "<unk>"
    return vocab


@pytest.fixture
def mock_dataset() -> List[Dict[str, Any]]:
    """
    Provide mock dataset instances for testing.
    
    Returns:
        List: List of mock dataset instances
    """
    return [
        {
            "source": "John loves Mary",
            "target": "(John; loves; Mary)",
            "metadata": {"sentence_id": 0}
        },
        {
            "source": "The cat sleeps",
            "target": "(The cat; sleeps; )",
            "metadata": {"sentence_id": 1}
        }
    ]


@pytest.fixture(autouse=True)
def setup_random_seeds():
    """
    Set random seeds for reproducible testing.
    This fixture runs automatically for all tests.
    """
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)


@pytest.fixture
def mock_allennlp_config(temp_dir: Path) -> Path:
    """
    Create a mock AllenNLP configuration file for testing.
    
    Args:
        temp_dir: Temporary directory fixture
        
    Returns:
        Path: Path to the created config file
    """
    config_content = """
    {
        "dataset_reader": {
            "type": "copy_seq2multiseq",
            "max_tokens": 512
        },
        "train_data_path": "data/train.jsonl",
        "validation_data_path": "data/dev.jsonl", 
        "model": {
            "type": "copy_seq2seq_bahdanu"
        },
        "data_loader": {
            "batch_size": 32
        },
        "trainer": {
            "num_epochs": 1,
            "optimizer": "adam"
        }
    }
    """
    config_path = temp_dir / "test_config.json"
    config_path.write_text(config_content)
    return config_path


@pytest.fixture
def mock_environment_variables() -> Generator[None, None, None]:
    """
    Set up mock environment variables for testing.
    """
    test_env = {
        "CUDA_VISIBLE_DEVICES": "0",
        "OMP_NUM_THREADS": "1",
        "TESTING": "true"
    }
    
    with patch.dict(os.environ, test_env):
        yield


@pytest.fixture
def no_internet(monkeypatch):
    """
    Disable internet access for tests by mocking requests.
    """
    def mock_get(*args, **kwargs):
        raise ConnectionError("Internet disabled in test")
    
    def mock_post(*args, **kwargs):  
        raise ConnectionError("Internet disabled in test")
        
    monkeypatch.setattr("requests.get", mock_get)
    monkeypatch.setattr("requests.post", mock_post)


# Performance testing fixtures
@pytest.fixture
def performance_timer():
    """
    Simple timer fixture for performance testing.
    
    Usage:
        def test_something(performance_timer):
            with performance_timer() as timer:
                # do something
                pass
            assert timer.elapsed < 1.0  # Should complete in under 1 second
    """
    class Timer:
        def __init__(self):
            self.elapsed = 0
            self._start = None
            
        def __enter__(self):
            import time
            self._start = time.time()
            return self
            
        def __exit__(self, *args):
            import time
            self.elapsed = time.time() - self._start
    
    return Timer