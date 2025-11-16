"""Tests for OCR processing."""

import pytest
from unittest.mock import patch, MagicMock
from ocr_tool.ocr import OCRProcessor


@patch('ocr_tool.ocr.vision.ImageAnnotatorClient')
def test_ocr_processor_init(mock_client_class):
    """Test OCRProcessor initialization."""
    processor = OCRProcessor(language="ja", ocr_type="document", verbose=True)
    
    assert processor.language == "ja"
    assert processor.ocr_type == "document"
    assert processor.verbose is True
    assert mock_client_class.called


@patch('ocr_tool.ocr.vision.ImageAnnotatorClient')
def test_process_image_document_type(mock_client_class, sample_image_path, mock_vision_client):
    """Test processing image with DOCUMENT_TEXT_DETECTION."""
    mock_client_class.return_value = mock_vision_client
    
    processor = OCRProcessor(language="ja", ocr_type="document")
    response, processing_time = processor.process_image(sample_image_path)
    
    assert mock_vision_client.document_text_detection.called
    assert processing_time > 0


@patch('ocr_tool.ocr.vision.ImageAnnotatorClient')
def test_process_image_text_type(mock_client_class, sample_image_path, mock_vision_client):
    """Test processing image with TEXT_DETECTION."""
    mock_client_class.return_value = mock_vision_client
    
    processor = OCRProcessor(language="ja", ocr_type="text")
    response, processing_time = processor.process_image(sample_image_path)
    
    assert mock_vision_client.text_detection.called
    assert processing_time > 0


@patch('ocr_tool.ocr.vision.ImageAnnotatorClient')
def test_extract_text(mock_client_class, sample_image_path, mock_vision_client):
    """Test text extraction from response."""
    mock_client_class.return_value = mock_vision_client
    
    processor = OCRProcessor()
    response, _ = processor.process_image(sample_image_path)
    text = processor.extract_text(response)
    
    assert text == "春はあけぼの"


@patch('ocr_tool.ocr.vision.ImageAnnotatorClient')
def test_extract_word_level_data(mock_client_class, sample_image_path, mock_vision_client):
    """Test word-level data extraction."""
    mock_client_class.return_value = mock_vision_client
    
    processor = OCRProcessor()
    response, _ = processor.process_image(sample_image_path)
    word_data = processor.extract_word_level_data(response)
    
    assert len(word_data) == 2
    assert word_data[0]["text"] == "春"
    assert word_data[1]["text"] == "は"
    assert "bounding_box" in word_data[0]


@patch('ocr_tool.ocr.vision.ImageAnnotatorClient')
def test_extract_character_level_data(mock_client_class, sample_image_path, mock_vision_client):
    """Test character-level data extraction."""
    mock_client_class.return_value = mock_vision_client
    
    processor = OCRProcessor()
    response, _ = processor.process_image(sample_image_path)
    char_data = processor.extract_character_level_data(response)
    
    assert len(char_data) >= 1
    assert "text" in char_data[0]
    assert "bounding_box" in char_data[0]
    assert "confidence" in char_data[0]


@patch('ocr_tool.ocr.vision.ImageAnnotatorClient')
def test_get_confidence_scores(mock_client_class, sample_image_path, mock_vision_client):
    """Test confidence score extraction."""
    mock_client_class.return_value = mock_vision_client
    
    processor = OCRProcessor()
    response, _ = processor.process_image(sample_image_path)
    scores = processor.get_confidence_scores(response)
    
    assert "overall" in scores
    assert "page_level" in scores
    assert "block_level" in scores
    assert scores["overall"] > 0
