"""OCR processing using Google Cloud Vision API."""

import time
from pathlib import Path
from typing import Any, Optional

from google.cloud import vision
from google.cloud.vision_v1 import AnnotateImageResponse


class OCRProcessor:
    """Process images using Google Cloud Vision API for OCR."""
    
    def __init__(
        self,
        language: str = "ja",
        ocr_type: str = "document",
        verbose: bool = False
    ) -> None:
        """
        Initialize the OCR processor.
        
        Args:
            language: BCP47 language code (e.g., 'ja', 'en'). Use 'auto' for auto-detection.
            ocr_type: OCR detection type - 'text' or 'document'
            verbose: Enable verbose logging
        """
        self.language = language
        self.ocr_type = ocr_type
        self.verbose = verbose
        self.client = vision.ImageAnnotatorClient()
    
    def process_image(self, image_path: Path) -> tuple[AnnotateImageResponse, float]:
        """
        Process an image file with OCR.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Tuple of (API response, processing time in milliseconds)
            
        Raises:
            Exception: If the API request fails
        """
        if self.verbose:
            print(f"Reading image: {image_path}")
        
        # Read image file
        with open(image_path, 'rb') as image_file:
            content = image_file.read()
        
        image = vision.Image(content=content)
        
        # Prepare image context with language hints
        image_context = None
        if self.language and self.language.lower() != 'auto':
            image_context = vision.ImageContext(
                language_hints=[self.language]
            )
            if self.verbose:
                print(f"Using language hint: {self.language}")
        
        # Measure processing time
        start_time = time.time()
        
        # Perform OCR based on type
        if self.ocr_type == 'document':
            if self.verbose:
                print("Using DOCUMENT_TEXT_DETECTION")
            response = self.client.document_text_detection(
                image=image,
                image_context=image_context
            )
        else:
            if self.verbose:
                print("Using TEXT_DETECTION")
            response = self.client.text_detection(
                image=image,
                image_context=image_context
            )
        
        processing_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        # Check for errors
        if response.error.message:
            raise Exception(
                f"Vision API error: {response.error.message}\n"
                "For more info on error messages, check: "
                "https://cloud.google.com/apis/design/errors"
            )
        
        if self.verbose:
            text_count = len(response.text_annotations) if response.text_annotations else 0
            print(f"Detected {text_count} text annotations")
            print(f"Processing time: {processing_time:.2f}ms")
        
        return response, processing_time
    
    def extract_text(self, response: AnnotateImageResponse) -> str:
        """
        Extract all text from the OCR response.
        
        Args:
            response: Vision API response
            
        Returns:
            Complete extracted text
        """
        if response.text_annotations:
            # First annotation contains all text
            return response.text_annotations[0].description
        return ""
    
    def extract_word_level_data(self, response: AnnotateImageResponse) -> list[dict[str, Any]]:
        """
        Extract word-level bounding boxes and text.
        
        Args:
            response: Vision API response
            
        Returns:
            List of dictionaries containing word text and bounding box coordinates
        """
        word_data = []
        
        # text_annotations contains word-level information
        # Skip the first one as it contains all text
        if response.text_annotations and len(response.text_annotations) > 1:
            for annotation in response.text_annotations[1:]:
                vertices = [
                    {"x": vertex.x, "y": vertex.y}
                    for vertex in annotation.bounding_poly.vertices
                ]
                word_data.append({
                    "text": annotation.description,
                    "bounding_box": vertices
                })
        
        return word_data
    
    def extract_character_level_data(
        self, 
        response: AnnotateImageResponse
    ) -> list[dict[str, Any]]:
        """
        Extract character-level bounding boxes and text from full text annotation.
        
        Args:
            response: Vision API response
            
        Returns:
            List of dictionaries containing character text and bounding box coordinates
        """
        character_data = []
        
        if hasattr(response, 'full_text_annotation') and response.full_text_annotation:
            for page in response.full_text_annotation.pages:
                for block in page.blocks:
                    for paragraph in block.paragraphs:
                        for word in paragraph.words:
                            for symbol in word.symbols:
                                vertices = [
                                    {"x": vertex.x, "y": vertex.y}
                                    for vertex in symbol.bounding_box.vertices
                                ]
                                character_data.append({
                                    "text": symbol.text,
                                    "bounding_box": vertices,
                                    "confidence": symbol.confidence if hasattr(symbol, 'confidence') else None
                                })
        
        return character_data
    
    def get_confidence_scores(self, response: AnnotateImageResponse) -> dict[str, float]:
        """
        Extract confidence scores from the response.
        
        Args:
            response: Vision API response
            
        Returns:
            Dictionary containing various confidence scores
        """
        scores = {
            "overall": 0.0,
            "page_level": [],
            "block_level": [],
            "paragraph_level": [],
            "word_level": [],
            "symbol_level": []
        }
        
        if hasattr(response, 'full_text_annotation') and response.full_text_annotation:
            page_confidences = []
            block_confidences = []
            paragraph_confidences = []
            word_confidences = []
            symbol_confidences = []
            
            for page in response.full_text_annotation.pages:
                if hasattr(page, 'confidence'):
                    page_confidences.append(page.confidence)
                
                for block in page.blocks:
                    if hasattr(block, 'confidence'):
                        block_confidences.append(block.confidence)
                    
                    for paragraph in block.paragraphs:
                        if hasattr(paragraph, 'confidence'):
                            paragraph_confidences.append(paragraph.confidence)
                        
                        for word in paragraph.words:
                            if hasattr(word, 'confidence'):
                                word_confidences.append(word.confidence)
                            
                            for symbol in word.symbols:
                                if hasattr(symbol, 'confidence'):
                                    symbol_confidences.append(symbol.confidence)
            
            scores["page_level"] = page_confidences
            scores["block_level"] = block_confidences
            scores["paragraph_level"] = paragraph_confidences
            scores["word_level"] = word_confidences
            scores["symbol_level"] = symbol_confidences
            
            # Calculate overall confidence as average of page confidences
            if page_confidences:
                scores["overall"] = sum(page_confidences) / len(page_confidences)
        
        return scores
