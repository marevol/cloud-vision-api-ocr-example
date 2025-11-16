"""JSON serialization utilities for OCR results."""

import json
from pathlib import Path
from typing import Any

from google.cloud.vision_v1 import AnnotateImageResponse
from google.protobuf.json_format import MessageToDict


class OCRResultSerializer:
    """Serialize OCR results to JSON format."""
    
    def __init__(self, verbose: bool = False) -> None:
        """
        Initialize the serializer.
        
        Args:
            verbose: Enable verbose logging
        """
        self.verbose = verbose
    
    def serialize_to_file(
        self,
        output_path: Path,
        response: AnnotateImageResponse,
        word_data: list[dict[str, Any]],
        character_data: list[dict[str, Any]],
        processing_time: float,
        language: str,
        ocr_type: str,
        all_text: str,
        confidence_scores: dict[str, Any]
    ) -> None:
        """
        Serialize OCR results to a JSON file.
        
        Args:
            output_path: Path to the output JSON file
            response: Vision API response
            word_data: Word-level annotations
            character_data: Character-level annotations
            processing_time: Processing time in milliseconds
            language: Language code used
            ocr_type: OCR type used
            all_text: Complete extracted text
            confidence_scores: Confidence score data
        """
        if self.verbose:
            print(f"Serializing results to JSON: {output_path}")
        
        # Convert protobuf response to dict
        response_dict = MessageToDict(response._pb)
        
        # Build the output structure
        output_data = {
            "metadata": {
                "ocr_type": ocr_type,
                "language": language if language.lower() != 'auto' else "auto-detected",
                "processing_time_ms": round(processing_time, 2),
                "overall_confidence": round(confidence_scores.get("overall", 0.0), 4),
                "word_count": len(word_data),
                "character_count": len(character_data)
            },
            "extracted_text": {
                "full_text": all_text,
                "lines": all_text.split('\n') if all_text else []
            },
            "word_level_annotations": word_data,
            "character_level_annotations": character_data,
            "confidence_scores": {
                "overall": round(confidence_scores.get("overall", 0.0), 4),
                "page_level": [round(c, 4) for c in confidence_scores.get("page_level", [])],
                "block_level": [round(c, 4) for c in confidence_scores.get("block_level", [])],
                "paragraph_level": [round(c, 4) for c in confidence_scores.get("paragraph_level", [])],
                "word_level": [round(c, 4) for c in confidence_scores.get("word_level", [])],
            },
            "raw_api_response": response_dict
        }
        
        # Write to file with pretty printing
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        if self.verbose:
            print(f"Successfully saved JSON output ({output_path.stat().st_size} bytes)")
    
    @staticmethod
    def load_from_file(file_path: Path) -> dict[str, Any]:
        """
        Load OCR results from a JSON file.
        
        Args:
            file_path: Path to the JSON file
            
        Returns:
            Parsed JSON data
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    @staticmethod
    def create_summary(data: dict[str, Any]) -> str:
        """
        Create a human-readable summary of OCR results.
        
        Args:
            data: Parsed JSON data from OCR results
            
        Returns:
            Formatted summary string
        """
        metadata = data.get('metadata', {})
        extracted = data.get('extracted_text', {})
        
        summary = []
        summary.append("=" * 60)
        summary.append("OCR RESULTS SUMMARY")
        summary.append("=" * 60)
        summary.append(f"OCR Type: {metadata.get('ocr_type', 'unknown')}")
        summary.append(f"Language: {metadata.get('language', 'unknown')}")
        summary.append(f"Processing Time: {metadata.get('processing_time_ms', 0):.2f} ms")
        summary.append(f"Confidence: {metadata.get('overall_confidence', 0) * 100:.1f}%")
        summary.append(f"Word Count: {metadata.get('word_count', 0)}")
        summary.append(f"Character Count: {metadata.get('character_count', 0)}")
        summary.append("-" * 60)
        summary.append("EXTRACTED TEXT:")
        summary.append("-" * 60)
        summary.append(extracted.get('full_text', '(no text detected)'))
        summary.append("=" * 60)
        
        return '\n'.join(summary)
