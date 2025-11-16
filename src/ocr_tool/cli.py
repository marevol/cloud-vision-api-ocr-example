"""Command-line argument parsing for the OCR tool."""

import argparse
import sys
from pathlib import Path
from typing import Optional


def validate_input_file(file_path: str) -> Path:
    """
    Validate that the input file exists and is readable.
    
    Args:
        file_path: Path to the input file
        
    Returns:
        Path object for the validated file
        
    Raises:
        argparse.ArgumentTypeError: If the file doesn't exist or is not readable
    """
    path = Path(file_path)
    if not path.exists():
        raise argparse.ArgumentTypeError(f"Input file does not exist: {file_path}")
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"Input path is not a file: {file_path}")
    if not path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif']:
        raise argparse.ArgumentTypeError(
            f"Unsupported image format: {path.suffix}. "
            "Supported formats: jpg, jpeg, png, gif, bmp, tiff, tif"
        )
    return path


def validate_output_file(file_path: str) -> Path:
    """
    Validate that the output file path is writable.
    
    Args:
        file_path: Path to the output file
        
    Returns:
        Path object for the output file
        
    Raises:
        argparse.ArgumentTypeError: If the output directory doesn't exist
    """
    path = Path(file_path)
    if not path.parent.exists():
        raise argparse.ArgumentTypeError(
            f"Output directory does not exist: {path.parent}"
        )
    return path


def validate_language_code(code: str) -> str:
    """
    Validate BCP47 language code format.
    
    Args:
        code: Language code to validate
        
    Returns:
        The validated language code
        
    Note:
        This performs basic validation only. The API will validate the actual
        language code support.
    """
    if not code or len(code) < 2:
        raise argparse.ArgumentTypeError(
            f"Invalid language code: {code}. Must be a valid BCP47 code (e.g., 'ja', 'en')"
        )
    return code


def create_parser() -> argparse.ArgumentParser:
    """
    Create and configure the argument parser.
    
    Returns:
        Configured ArgumentParser instance
    """
    parser = argparse.ArgumentParser(
        prog='ocr',
        description='OCR tool for manga and Japanese text using Google Cloud Vision API',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Basic usage with Japanese text (default)
  uv run ocr --input pics/manga.jpg --output output/manga.json --annotated output/manga_annotated.jpg
  
  # Specify English language
  uv run ocr --input pics/sign.jpg --output output/sign.json --annotated output/sign_annotated.jpg --language en
  
  # Use TEXT_DETECTION instead of DOCUMENT_TEXT_DETECTION
  uv run ocr --input pics/photo.jpg --output output/photo.json --annotated output/photo_annotated.jpg --ocr-type text

For more information, visit: https://github.com/marevol/cloud-vision-api-ocr-example
        '''
    )
    
    # Required arguments
    parser.add_argument(
        '--input',
        type=validate_input_file,
        required=True,
        help='Path to the input image file',
        metavar='FILE'
    )
    
    parser.add_argument(
        '--output',
        type=validate_output_file,
        required=True,
        help='Path to the output JSON file',
        metavar='FILE'
    )
    
    parser.add_argument(
        '--annotated',
        type=validate_output_file,
        required=True,
        help='Path to the annotated image output file',
        metavar='FILE'
    )
    
    # Optional arguments
    parser.add_argument(
        '--language',
        type=validate_language_code,
        default='ja',
        help='BCP47 language code for OCR (default: ja for Japanese). Use "auto" for auto-detection.',
        metavar='CODE'
    )
    
    parser.add_argument(
        '--ocr-type',
        choices=['text', 'document'],
        default='document',
        help='OCR detection type: "text" for TEXT_DETECTION (sparse text), '
             '"document" for DOCUMENT_TEXT_DETECTION (dense text, recommended for manga). '
             'Default: document',
        metavar='TYPE'
    )
    
    parser.add_argument(
        '--box-level',
        choices=['word', 'character', 'both'],
        default='both',
        help='Bounding box detail level: "word" for word-level only, '
             '"character" for character-level only, "both" for both levels. '
             'Default: both',
        metavar='LEVEL'
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version='%(prog)s 0.1.0'
    )
    
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    
    return parser


def parse_args(args: Optional[list[str]] = None) -> argparse.Namespace:
    """
    Parse command-line arguments.
    
    Args:
        args: List of arguments to parse. If None, uses sys.argv
        
    Returns:
        Parsed arguments namespace
    """
    parser = create_parser()
    return parser.parse_args(args)
