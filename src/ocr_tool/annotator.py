"""Image annotation with bounding boxes for detected text."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


class ImageAnnotator:
    """Annotate images with bounding boxes around detected text."""
    
    # Color constants (BGR format for OpenCV)
    COLOR_WORD_BOX = (0, 0, 255)  # Red for word-level boxes
    COLOR_CHAR_BOX = (255, 0, 0)  # Blue for character-level boxes
    THICKNESS_WORD = 2
    THICKNESS_CHAR = 1
    
    def __init__(self, box_level: str = "both", verbose: bool = False) -> None:
        """
        Initialize the image annotator.
        
        Args:
            box_level: Level of detail for bounding boxes - 'word', 'character', or 'both'
            verbose: Enable verbose logging
        """
        self.box_level = box_level
        self.verbose = verbose
    
    def annotate_image(
        self,
        image_path: Path,
        output_path: Path,
        word_data: list[dict[str, Any]],
        character_data: list[dict[str, Any]]
    ) -> None:
        """
        Create an annotated image with bounding boxes.
        
        Args:
            image_path: Path to the input image
            output_path: Path to save the annotated image
            word_data: List of word-level annotations with bounding boxes
            character_data: List of character-level annotations with bounding boxes
        """
        if self.verbose:
            print(f"Loading image: {image_path}")
        
        # Load image using OpenCV
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Draw character-level boxes first (if needed) so word boxes appear on top
        if self.box_level in ['character', 'both']:
            if self.verbose:
                print(f"Drawing {len(character_data)} character-level bounding boxes")
            self._draw_boxes(image, character_data, self.COLOR_CHAR_BOX, self.THICKNESS_CHAR)
        
        # Draw word-level boxes
        if self.box_level in ['word', 'both']:
            if self.verbose:
                print(f"Drawing {len(word_data)} word-level bounding boxes")
            self._draw_boxes(image, word_data, self.COLOR_WORD_BOX, self.THICKNESS_WORD)
        
        # Save annotated image
        if self.verbose:
            print(f"Saving annotated image: {output_path}")
        
        cv2.imwrite(str(output_path), image)
    
    def _draw_boxes(
        self,
        image: np.ndarray,
        data: list[dict[str, Any]],
        color: tuple[int, int, int],
        thickness: int
    ) -> None:
        """
        Draw bounding boxes on the image.
        
        Args:
            image: OpenCV image array (modified in-place)
            data: List of annotations with bounding boxes
            color: BGR color tuple for the boxes
            thickness: Line thickness for the boxes
        """
        for item in data:
            bounding_box = item.get('bounding_box', [])
            if len(bounding_box) < 3:
                continue  # Need at least 3 points for a polygon
            
            # Convert vertices to numpy array
            points = np.array([
                [vertex['x'], vertex['y']]
                for vertex in bounding_box
            ], dtype=np.int32)
            
            # Draw polygon (bounding box)
            cv2.polylines(
                image,
                [points],
                isClosed=True,
                color=color,
                thickness=thickness
            )
    
    @staticmethod
    def create_side_by_side_comparison(
        original_path: Path,
        annotated_path: Path,
        output_path: Path
    ) -> None:
        """
        Create a side-by-side comparison image.
        
        Args:
            original_path: Path to the original image
            annotated_path: Path to the annotated image
            output_path: Path to save the comparison image
        """
        # Load images using PIL for easier concatenation
        original = Image.open(original_path)
        annotated = Image.open(annotated_path)
        
        # Ensure both images have the same height
        if original.size[1] != annotated.size[1]:
            # Resize to match the smaller height
            target_height = min(original.size[1], annotated.size[1])
            original = original.resize(
                (int(original.size[0] * target_height / original.size[1]), target_height),
                Image.Resampling.LANCZOS
            )
            annotated = annotated.resize(
                (int(annotated.size[0] * target_height / annotated.size[1]), target_height),
                Image.Resampling.LANCZOS
            )
        
        # Create new image with combined width
        total_width = original.size[0] + annotated.size[0]
        combined = Image.new('RGB', (total_width, original.size[1]))
        
        # Paste images side by side
        combined.paste(original, (0, 0))
        combined.paste(annotated, (original.size[0], 0))
        
        # Save combined image
        combined.save(output_path)
