"""
Minimal validation test that can run without pytest.
This validates basic testing infrastructure setup.
"""

import sys
import os
from pathlib import Path


def test_python_version():
    """Verify Python version meets requirements."""
    print(f"Python version: {sys.version}")
    assert sys.version_info >= (3, 6, 1), "Python 3.6.1+ required"
    print("✓ Python version check passed")


def test_project_structure():
    """Verify project directory structure."""
    project_root = Path(__file__).parent.parent
    
    # Check main directories exist
    assert (project_root / "tests").exists(), "tests directory missing"
    assert (project_root / "tests" / "unit").exists(), "tests/unit directory missing"
    assert (project_root / "tests" / "integration").exists(), "tests/integration directory missing"
    assert (project_root / "pyproject.toml").exists(), "pyproject.toml missing"
    
    # Check __init__.py files exist
    assert (project_root / "tests" / "__init__.py").exists(), "tests/__init__.py missing"
    assert (project_root / "tests" / "unit" / "__init__.py").exists(), "tests/unit/__init__.py missing"
    assert (project_root / "tests" / "integration" / "__init__.py").exists(), "tests/integration/__init__.py missing"
    
    print("✓ Project structure check passed")


def test_pyproject_toml_structure():
    """Verify pyproject.toml has necessary testing configuration."""
    project_root = Path(__file__).parent.parent
    pyproject_path = project_root / "pyproject.toml"
    
    content = pyproject_path.read_text()
    
    # Check for key sections
    assert "[tool.pytest.ini_options]" in content, "Missing pytest configuration"
    assert "[tool.coverage.run]" in content, "Missing coverage configuration"
    assert "[tool.poetry]" in content, "Missing Poetry configuration"
    assert "pytest" in content, "Missing pytest dependency"
    
    print("✓ pyproject.toml structure check passed")


def test_gitignore_entries():
    """Verify .gitignore has testing entries."""
    project_root = Path(__file__).parent.parent
    gitignore_path = project_root / ".gitignore"
    
    if gitignore_path.exists():
        content = gitignore_path.read_text()
        
        # Check for testing-related entries
        assert ".pytest_cache/" in content, "Missing .pytest_cache/ in .gitignore"
        assert ".coverage" in content, "Missing .coverage in .gitignore"
        assert "htmlcov/" in content, "Missing htmlcov/ in .gitignore"
        assert "coverage.xml" in content, "Missing coverage.xml in .gitignore"
        
        print("✓ .gitignore entries check passed")
    else:
        print("! .gitignore not found, but that's optional")


def test_conftest_exists():
    """Verify conftest.py exists with basic content."""
    project_root = Path(__file__).parent.parent
    conftest_path = project_root / "tests" / "conftest.py"
    
    assert conftest_path.exists(), "conftest.py missing"
    
    content = conftest_path.read_text()
    assert "temp_dir" in content, "Missing temp_dir fixture"
    assert "@pytest.fixture" in content, "Missing pytest fixture decorators"
    
    print("✓ conftest.py check passed")


def run_all_tests():
    """Run all validation tests."""
    print("Running minimal infrastructure validation tests...\n")
    
    tests = [
        test_python_version,
        test_project_structure,
        test_pyproject_toml_structure,
        test_gitignore_entries,
        test_conftest_exists,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ {test.__name__} failed: {e}")
            failed += 1
        print()
    
    print(f"Results: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All infrastructure validation tests passed!")
        return True
    else:
        print("❌ Some tests failed")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)