"""Tests for image annotation."""

import pytest
import cv2
import numpy as np
from pathlib import Path
from ocr_tool.annotator import ImageAnnotator


def test_image_annotator_init():
    """Test ImageAnnotator initialization."""
    annotator = ImageAnnotator(box_level="both", verbose=True)
    
    assert annotator.box_level == "both"
    assert annotator.verbose is True


def test_annotate_image_word_level(tmp_path, sample_image_path, sample_word_data):
    """Test image annotation with word-level boxes."""
    output_path = tmp_path / "annotated_word.jpg"
    
    annotator = ImageAnnotator(box_level="word")
    annotator.annotate_image(
        image_path=sample_image_path,
        output_path=output_path,
        word_data=sample_word_data,
        character_data=[]
    )
    
    assert output_path.exists()
    
    # Verify the image was created and is valid
    image = cv2.imread(str(output_path))
    assert image is not None
    assert image.shape[0] > 0
    assert image.shape[1] > 0


def test_annotate_image_character_level(tmp_path, sample_image_path, sample_character_data):
    """Test image annotation with character-level boxes."""
    output_path = tmp_path / "annotated_char.jpg"
    
    annotator = ImageAnnotator(box_level="character")
    annotator.annotate_image(
        image_path=sample_image_path,
        output_path=output_path,
        word_data=[],
        character_data=sample_character_data
    )
    
    assert output_path.exists()


def test_annotate_image_both_levels(tmp_path, sample_image_path, sample_word_data, sample_character_data):
    """Test image annotation with both word and character boxes."""
    output_path = tmp_path / "annotated_both.jpg"
    
    annotator = ImageAnnotator(box_level="both")
    annotator.annotate_image(
        image_path=sample_image_path,
        output_path=output_path,
        word_data=sample_word_data,
        character_data=sample_character_data
    )
    
    assert output_path.exists()


def test_annotate_image_invalid_path(tmp_path, sample_word_data):
    """Test annotation with invalid image path."""
    output_path = tmp_path / "annotated.jpg"
    invalid_path = Path("/nonexistent/image.jpg")
    
    annotator = ImageAnnotator()
    
    with pytest.raises(ValueError, match="Failed to load image"):
        annotator.annotate_image(
            image_path=invalid_path,
            output_path=output_path,
            word_data=sample_word_data,
            character_data=[]
        )


def test_create_side_by_side_comparison(tmp_path, sample_image_path):
    """Test creating side-by-side comparison image."""
    # Create a second image for comparison
    annotated_path = tmp_path / "annotated.jpg"
    
    # Copy the original image as annotated for testing
    import shutil
    shutil.copy(sample_image_path, annotated_path)
    
    output_path = tmp_path / "comparison.jpg"
    
    ImageAnnotator.create_side_by_side_comparison(
        original_path=sample_image_path,
        annotated_path=annotated_path,
        output_path=output_path
    )
    
    assert output_path.exists()
    
    # Verify the combined image is wider
    from PIL import Image
    original = Image.open(sample_image_path)
    combined = Image.open(output_path)
    
    assert combined.size[0] >= original.size[0] * 2
