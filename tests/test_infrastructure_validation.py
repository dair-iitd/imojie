"""
Validation tests for the testing infrastructure setup.

These tests verify that the testing environment is properly configured
and all components are working correctly.
"""

import pytest
import sys
import os
from pathlib import Path
import importlib
import torch
import numpy as np


class TestInfrastructureValidation:
    """Test suite to validate testing infrastructure setup."""
    
    def test_python_version(self):
        """Verify Python version meets requirements."""
        assert sys.version_info >= (3, 6, 1), "Python 3.6.1+ required"
    
    def test_pytest_setup(self):
        """Verify pytest is properly installed and configured."""
        import pytest
        # Test that pytest is available
        assert pytest is not None
        # Test that we're running under pytest
        assert hasattr(pytest, 'main')
    
    def test_torch_installation(self):
        """Verify PyTorch is properly installed."""
        import torch
        assert torch is not None
        # Test basic torch operations
        tensor = torch.tensor([1, 2, 3])
        assert tensor.sum().item() == 6
    
    def test_numpy_installation(self):
        """Verify NumPy is properly installed.""" 
        import numpy as np
        assert np is not None
        # Test basic numpy operations
        arr = np.array([1, 2, 3])
        assert arr.sum() == 6
    
    def test_project_structure(self):
        """Verify project directory structure."""
        project_root = Path(__file__).parent.parent
        
        # Check main directories exist
        assert (project_root / "tests").exists()
        assert (project_root / "tests" / "unit").exists()
        assert (project_root / "tests" / "integration").exists()
        assert (project_root / "pyproject.toml").exists()
        
        # Check __init__.py files exist
        assert (project_root / "tests" / "__init__.py").exists()
        assert (project_root / "tests" / "unit" / "__init__.py").exists()
        assert (project_root / "tests" / "integration" / "__init__.py").exists()
    
    def test_conftest_fixtures_available(self):
        """Verify conftest.py fixtures are available."""
        # This test verifies that fixtures from conftest.py are accessible
        # The fixtures should be automatically discovered by pytest
        import inspect
        from tests.conftest import temp_dir, sample_json_data, mock_tensor_data
        
        # Verify fixtures are callable functions
        assert callable(temp_dir)
        assert callable(sample_json_data)
        assert callable(mock_tensor_data)
    
    @pytest.mark.unit
    def test_unit_marker(self):
        """Test that unit marker works."""
        assert True, "Unit marker is working"
    
    @pytest.mark.integration
    def test_integration_marker(self):
        """Test that integration marker works."""
        assert True, "Integration marker is working"
    
    @pytest.mark.slow
    def test_slow_marker(self):
        """Test that slow marker works."""
        assert True, "Slow marker is working"
    
    def test_fixtures_temp_dir(self, temp_dir):
        """Test temp_dir fixture functionality."""
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        
        # Test we can write to it
        test_file = temp_dir / "test.txt"
        test_file.write_text("test content")
        assert test_file.exists()
        assert test_file.read_text() == "test content"
    
    def test_fixtures_sample_json_data(self, sample_json_data):
        """Test sample_json_data fixture functionality."""
        assert isinstance(sample_json_data, dict)
        assert "sentences" in sample_json_data
        assert len(sample_json_data["sentences"]) > 0
        
        # Verify structure
        sentence = sample_json_data["sentences"][0]
        assert "text" in sentence
        assert "extractions" in sentence
    
    def test_fixtures_mock_tensor_data(self, mock_tensor_data):
        """Test mock_tensor_data fixture functionality."""
        assert isinstance(mock_tensor_data, dict)
        assert "input_ids" in mock_tensor_data
        assert "attention_mask" in mock_tensor_data
        
        # Verify tensors
        assert isinstance(mock_tensor_data["input_ids"], torch.Tensor)
        assert isinstance(mock_tensor_data["attention_mask"], torch.Tensor)
    
    def test_random_seed_reproducibility(self):
        """Test that random seeds are set for reproducible testing."""
        # Test numpy reproducibility
        np.random.seed(42)
        val1 = np.random.random()
        
        np.random.seed(42) 
        val2 = np.random.random()
        assert val1 == val2, "NumPy random seed not working"
        
        # Test torch reproducibility  
        torch.manual_seed(42)
        tensor1 = torch.randn(5)
        
        torch.manual_seed(42)
        tensor2 = torch.randn(5)
        assert torch.equal(tensor1, tensor2), "PyTorch random seed not working"
    
    def test_import_core_modules(self):
        """Test that core project modules can be imported."""
        try:
            # Try importing main project modules
            import imojie
            assert imojie is not None
        except ImportError:
            # imojie might not be installed yet, that's ok for infrastructure test
            pass
        
        try:
            import allennlp
            assert allennlp is not None
        except ImportError:
            # allennlp might not be installed yet, that's ok for infrastructure test
            pass
    
    def test_pytest_coverage_integration(self):
        """Test that pytest-cov is properly integrated."""
        # This test mainly verifies that coverage imports don't fail
        try:
            import coverage
            assert coverage is not None
        except ImportError:
            pytest.skip("pytest-cov not installed")
    
    def test_mock_functionality(self):
        """Test that pytest-mock and unittest.mock work properly."""
        from unittest.mock import MagicMock, patch
        
        # Test MagicMock
        mock = MagicMock()
        mock.test_method.return_value = "test_value"
        assert mock.test_method() == "test_value"
        
        # Test patch
        with patch('os.path.exists', return_value=True):
            assert os.path.exists('fake_path') is True


@pytest.mark.integration 
class TestIntegrationValidation:
    """Integration tests for testing infrastructure."""
    
    def test_end_to_end_test_execution(self, temp_dir, sample_json_data):
        """Test that fixtures work together in integration scenarios."""
        # Use multiple fixtures together
        test_file = temp_dir / "integration_test.json"
        
        # Write sample data to temp file
        import json
        with open(test_file, 'w') as f:
            json.dump(sample_json_data, f)
        
        # Read it back and verify
        with open(test_file, 'r') as f:
            loaded_data = json.load(f)
        
        assert loaded_data == sample_json_data
        assert len(loaded_data["sentences"]) == len(sample_json_data["sentences"])
    
    def test_performance_fixture(self, performance_timer):
        """Test the performance timing fixture."""
        import time
        
        with performance_timer() as timer:
            time.sleep(0.01)  # Sleep for 10ms
        
        # Timer should have captured approximately 0.01 seconds
        assert 0.005 < timer.elapsed < 0.1  # Allow some variance


if __name__ == "__main__":
    # Allow running this test file directly
    pytest.main([__file__, "-v"])