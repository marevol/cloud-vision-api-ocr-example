"""Tests for CLI argument parsing."""

import pytest
import argparse
from pathlib import Path
from ocr_tool.cli import (
    validate_input_file,
    validate_output_file,
    validate_language_code,
    parse_args
)


def test_validate_input_file(sample_image_path):
    """Test input file validation."""
    result = validate_input_file(str(sample_image_path))
    assert isinstance(result, Path)
    assert result == sample_image_path


def test_validate_input_file_not_exists():
    """Test input file validation with non-existent file."""
    with pytest.raises(argparse.ArgumentTypeError, match="does not exist"):
        validate_input_file("/nonexistent/file.jpg")


def test_validate_input_file_wrong_format(tmp_path):
    """Test input file validation with unsupported format."""
    txt_file = tmp_path / "test.txt"
    txt_file.write_text("test")
    
    with pytest.raises(argparse.ArgumentTypeError, match="Unsupported image format"):
        validate_input_file(str(txt_file))


def test_validate_output_file(tmp_path):
    """Test output file validation."""
    output_file = tmp_path / "output.json"
    result = validate_output_file(str(output_file))
    assert isinstance(result, Path)
    assert result == output_file


def test_validate_output_file_nonexistent_dir():
    """Test output file validation with non-existent directory."""
    with pytest.raises(argparse.ArgumentTypeError, match="directory does not exist"):
        validate_output_file("/nonexistent/dir/output.json")


def test_validate_language_code():
    """Test language code validation."""
    assert validate_language_code("ja") == "ja"
    assert validate_language_code("en") == "en"
    assert validate_language_code("en-US") == "en-US"


def test_validate_language_code_invalid():
    """Test language code validation with invalid code."""
    with pytest.raises(argparse.ArgumentTypeError, match="Invalid language code"):
        validate_language_code("")
    
    with pytest.raises(argparse.ArgumentTypeError, match="Invalid language code"):
        validate_language_code("x")


def test_parse_args_minimal(tmp_path, sample_image_path):
    """Test parsing minimal required arguments."""
    output_json = tmp_path / "output.json"
    output_img = tmp_path / "annotated.jpg"
    
    args = parse_args([
        '--input', str(sample_image_path),
        '--output', str(output_json),
        '--annotated', str(output_img)
    ])
    
    assert args.input == sample_image_path
    assert args.output == output_json
    assert args.annotated == output_img
    assert args.language == 'ja'  # Default
    assert args.ocr_type == 'document'  # Default
    assert args.box_level == 'both'  # Default


def test_parse_args_full(tmp_path, sample_image_path):
    """Test parsing all arguments."""
    output_json = tmp_path / "output.json"
    output_img = tmp_path / "annotated.jpg"
    
    args = parse_args([
        '--input', str(sample_image_path),
        '--output', str(output_json),
        '--annotated', str(output_img),
        '--language', 'en',
        '--ocr-type', 'text',
        '--box-level', 'word',
        '--verbose'
    ])
    
    assert args.input == sample_image_path
    assert args.output == output_json
    assert args.annotated == output_img
    assert args.language == 'en'
    assert args.ocr_type == 'text'
    assert args.box_level == 'word'
    assert args.verbose is True
