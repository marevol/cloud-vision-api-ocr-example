"""Main entry point for the OCR tool."""

import sys
from pathlib import Path
from dotenv import load_dotenv

from .cli import parse_args
from .ocr import OCRProcessor
from .annotator import ImageAnnotator
from .json_output import OCRResultSerializer
from .utils import (
    setup_google_cloud_auth,
    ensure_output_directory,
    log_verbose,
    log_error
)


def main() -> int:
    """
    Main function for the OCR tool.

    Returns:
        Exit code (0 for success, 1 for error)
    """
    # Load environment variables from .env file
    load_dotenv()

    # Parse command-line arguments
    try:
        args = parse_args()
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1
    
    verbose = args.verbose
    
    try:
        # Setup Google Cloud authentication
        log_verbose("Checking Google Cloud credentials", verbose)
        setup_google_cloud_auth()
        
        # Ensure output directories exist
        ensure_output_directory(args.output)
        ensure_output_directory(args.annotated)
        
        # Initialize OCR processor
        log_verbose(f"Initializing OCR processor (type: {args.ocr_type}, language: {args.language})", verbose)
        processor = OCRProcessor(
            language=args.language,
            ocr_type=args.ocr_type,
            verbose=verbose
        )
        
        # Process image
        log_verbose(f"Processing image: {args.input}", verbose)
        response, processing_time = processor.process_image(args.input)
        
        # Extract data
        log_verbose("Extracting text and coordinates", verbose)
        all_text = processor.extract_text(response)
        word_data = processor.extract_word_level_data(response)
        character_data = processor.extract_character_level_data(response)
        confidence_scores = processor.get_confidence_scores(response)
        
        # Save JSON output
        log_verbose(f"Saving JSON output: {args.output}", verbose)
        serializer = OCRResultSerializer(verbose=verbose)
        serializer.serialize_to_file(
            output_path=args.output,
            response=response,
            word_data=word_data,
            character_data=character_data,
            processing_time=processing_time,
            language=args.language,
            ocr_type=args.ocr_type,
            all_text=all_text,
            confidence_scores=confidence_scores
        )
        
        # Create annotated image
        log_verbose(f"Creating annotated image: {args.annotated}", verbose)
        annotator = ImageAnnotator(
            box_level=args.box_level,
            verbose=verbose
        )
        annotator.annotate_image(
            image_path=args.input,
            output_path=args.annotated,
            word_data=word_data,
            character_data=character_data
        )
        
        # Print success message
        print(f"✓ OCR processing completed successfully")
        print(f"  Input:      {args.input}")
        print(f"  JSON:       {args.output}")
        print(f"  Annotated:  {args.annotated}")
        print(f"  Text found: {len(all_text)} characters")
        print(f"  Confidence: {confidence_scores.get('overall', 0) * 100:.1f}%")
        print(f"  Time:       {processing_time:.2f}ms")
        
        if verbose and all_text:
            print("\nExtracted text:")
            print("-" * 60)
            print(all_text)
            print("-" * 60)
        
        return 0
        
    except Exception as e:
        log_error(f"OCR processing failed: {str(e)}")
        if verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
