"""
Cloud Vision API OCR Tool

A tool for performing OCR on manga and Japanese text using Google Cloud Vision API.
"""

__version__ = "0.1.0"
__author__ = "Shinsuke Sugaya"
__license__ = "Apache-2.0"

from .ocr import OCRProcessor
from .annotator import ImageAnnotator
from .json_output import OCRResultSerializer

__all__ = [
    "OCRProcessor",
    "ImageAnnotator",
    "OCRResultSerializer",
]
