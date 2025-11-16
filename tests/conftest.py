"""Pytest configuration and fixtures."""

import pytest
from pathlib import Path
from unittest.mock import Mock, MagicMock
from google.cloud.vision_v1 import AnnotateImageResponse


@pytest.fixture
def mock_vision_client(monkeypatch):
    """Mock Google Cloud Vision client."""
    mock_client = MagicMock()
    
    # Mock text_detection response
    mock_response = MagicMock(spec=AnnotateImageResponse)
    mock_response.error.message = ""
    
    # Mock text annotations (word level)
    mock_annotation_all = MagicMock()
    mock_annotation_all.description = "春はあけぼの"
    
    mock_annotation_word1 = MagicMock()
    mock_annotation_word1.description = "春"
    mock_annotation_word1.bounding_poly.vertices = [
        MagicMock(x=10, y=10),
        MagicMock(x=50, y=10),
        MagicMock(x=50, y=50),
        MagicMock(x=10, y=50),
    ]
    
    mock_annotation_word2 = MagicMock()
    mock_annotation_word2.description = "は"
    mock_annotation_word2.bounding_poly.vertices = [
        MagicMock(x=60, y=10),
        MagicMock(x=80, y=10),
        MagicMock(x=80, y=50),
        MagicMock(x=60, y=50),
    ]
    
    mock_response.text_annotations = [
        mock_annotation_all,
        mock_annotation_word1,
        mock_annotation_word2,
    ]
    
    # Mock full text annotation (character level)
    mock_page = MagicMock()
    mock_page.confidence = 0.95
    
    mock_block = MagicMock()
    mock_block.confidence = 0.94
    
    mock_paragraph = MagicMock()
    mock_paragraph.confidence = 0.93
    
    mock_word = MagicMock()
    mock_word.confidence = 0.92
    
    mock_symbol1 = MagicMock()
    mock_symbol1.text = "春"
    mock_symbol1.confidence = 0.96
    mock_symbol1.bounding_box.vertices = [
        MagicMock(x=10, y=10),
        MagicMock(x=50, y=10),
        MagicMock(x=50, y=50),
        MagicMock(x=10, y=50),
    ]
    
    mock_word.symbols = [mock_symbol1]
    mock_paragraph.words = [mock_word]
    mock_block.paragraphs = [mock_paragraph]
    mock_page.blocks = [mock_block]
    
    mock_response.full_text_annotation.pages = [mock_page]
    
    mock_client.text_detection.return_value = mock_response
    mock_client.document_text_detection.return_value = mock_response
    
    return mock_client


@pytest.fixture
def sample_image_path(tmp_path):
    """Create a sample image file for testing."""
    import numpy as np
    import cv2
    
    # Create a simple test image
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image.fill(255)  # White background
    
    # Add some text
    cv2.putText(
        image,
        "Test",
        (50, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 0),
        2
    )
    
    image_path = tmp_path / "test_image.jpg"
    cv2.imwrite(str(image_path), image)
    
    return image_path


@pytest.fixture
def sample_word_data():
    """Sample word-level data for testing."""
    return [
        {
            "text": "春",
            "bounding_box": [
                {"x": 10, "y": 10},
                {"x": 50, "y": 10},
                {"x": 50, "y": 50},
                {"x": 10, "y": 50},
            ]
        },
        {
            "text": "は",
            "bounding_box": [
                {"x": 60, "y": 10},
                {"x": 80, "y": 10},
                {"x": 80, "y": 50},
                {"x": 60, "y": 50},
            ]
        }
    ]


@pytest.fixture
def sample_character_data():
    """Sample character-level data for testing."""
    return [
        {
            "text": "春",
            "bounding_box": [
                {"x": 10, "y": 10},
                {"x": 50, "y": 10},
                {"x": 50, "y": 50},
                {"x": 10, "y": 50},
            ],
            "confidence": 0.96
        }
    ]
