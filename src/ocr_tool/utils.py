"""Utility functions for the OCR tool."""

import os
import sys
from pathlib import Path
from typing import Optional


def setup_google_cloud_auth() -> None:
    """
    Set up Google Cloud authentication.
    
    Checks for GOOGLE_APPLICATION_CREDENTIALS environment variable
    and validates the credentials file.
    
    Raises:
        RuntimeError: If credentials are not properly configured
    """
    creds_path = os.environ.get('GOOGLE_APPLICATION_CREDENTIALS')
    
    if not creds_path:
        raise RuntimeError(
            "Google Cloud credentials not configured.\n\n"
            "Please set the GOOGLE_APPLICATION_CREDENTIALS environment variable:\n"
            "  export GOOGLE_APPLICATION_CREDENTIALS='/path/to/credentials.json'\n\n"
            "For setup instructions, see:\n"
            "  https://cloud.google.com/vision/docs/setup\n"
            "  https://cloud.google.com/docs/authentication/getting-started"
        )
    
    creds_file = Path(creds_path)
    if not creds_file.exists():
        raise RuntimeError(
            f"Credentials file not found: {creds_path}\n\n"
            "Please ensure the file exists and the path is correct."
        )
    
    if not creds_file.is_file():
        raise RuntimeError(
            f"Credentials path is not a file: {creds_path}"
        )


def ensure_output_directory(file_path: Path) -> None:
    """
    Ensure that the output directory exists, creating it if necessary.
    
    Args:
        file_path: Path to the output file
    """
    output_dir = file_path.parent
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)


def log_verbose(message: str, verbose: bool = False) -> None:
    """
    Print a message if verbose mode is enabled.
    
    Args:
        message: Message to print
        verbose: Whether verbose mode is enabled
    """
    if verbose:
        print(f"[INFO] {message}", file=sys.stderr)


def log_error(message: str) -> None:
    """
    Print an error message to stderr.
    
    Args:
        message: Error message to print
    """
    print(f"[ERROR] {message}", file=sys.stderr)


def get_image_format(file_path: Path) -> str:
    """
    Get the image format based on file extension.
    
    Args:
        file_path: Path to the image file
        
    Returns:
        Lowercase file extension without the dot (e.g., 'jpg', 'png')
    """
    return file_path.suffix.lower().lstrip('.')


def format_confidence(confidence: float) -> str:
    """
    Format a confidence score as a percentage.
    
    Args:
        confidence: Confidence score between 0 and 1
        
    Returns:
        Formatted percentage string (e.g., '95.2%')
    """
    return f"{confidence * 100:.1f}%"
