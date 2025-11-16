"""Tests for JSON output serialization."""

import pytest
import json
from unittest.mock import patch, MagicMock
from ocr_tool.json_output import OCRResultSerializer


def test_serializer_init():
    """Test OCRResultSerializer initialization."""
    serializer = OCRResultSerializer(verbose=True)
    assert serializer.verbose is True


@patch('ocr_tool.json_output.MessageToDict')
def test_serialize_to_file(mock_message_to_dict, tmp_path, sample_word_data, sample_character_data):
    """Test serializing OCR results to JSON file."""
    output_path = tmp_path / "output.json"
    
    # Mock response
    mock_response = MagicMock()
    mock_message_to_dict.return_value = {"mock": "response"}
    
    confidence_scores = {
        "overall": 0.95,
        "page_level": [0.95],
        "block_level": [0.94],
        "paragraph_level": [0.93],
        "word_level": [0.92]
    }
    
    serializer = OCRResultSerializer()
    serializer.serialize_to_file(
        output_path=output_path,
        response=mock_response,
        word_data=sample_word_data,
        character_data=sample_character_data,
        processing_time=123.45,
        language="ja",
        ocr_type="document",
        all_text="春はあけぼの",
        confidence_scores=confidence_scores
    )
    
    assert output_path.exists()
    
    # Load and verify JSON content
    with open(output_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    assert "metadata" in data
    assert data["metadata"]["ocr_type"] == "document"
    assert data["metadata"]["language"] == "ja"
    assert data["metadata"]["processing_time_ms"] == 123.45
    assert "extracted_text" in data
    assert data["extracted_text"]["full_text"] == "春はあけぼの"
    assert "word_level_annotations" in data
    assert "character_level_annotations" in data
    assert "confidence_scores" in data
    assert "raw_api_response" in data


def test_load_from_file(tmp_path):
    """Test loading OCR results from JSON file."""
    test_data = {
        "metadata": {"ocr_type": "document"},
        "extracted_text": {"full_text": "test"}
    }
    
    json_path = tmp_path / "test.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(test_data, f)
    
    loaded_data = OCRResultSerializer.load_from_file(json_path)
    
    assert loaded_data == test_data


def test_create_summary():
    """Test creating a summary from OCR results."""
    data = {
        "metadata": {
            "ocr_type": "document",
            "language": "ja",
            "processing_time_ms": 123.45,
            "overall_confidence": 0.95,
            "word_count": 5,
            "character_count": 10
        },
        "extracted_text": {
            "full_text": "春はあけぼの"
        }
    }
    
    summary = OCRResultSerializer.create_summary(data)
    
    assert "OCR RESULTS SUMMARY" in summary
    assert "document" in summary
    assert "ja" in summary
    assert "123.45" in summary
    assert "95.0%" in summary
    assert "春はあけぼの" in summary
