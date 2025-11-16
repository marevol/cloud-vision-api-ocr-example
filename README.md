# Cloud Vision API OCR Example

OCR tool for Japanese text using Google Cloud Vision API.

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

## Features

- **DOCUMENT_TEXT_DETECTION**: Optimized for dense text like documents
- **Dual Bounding Boxes**: Visualize both word-level (red) and character-level (blue) text detection
- **Comprehensive JSON Output**: Detailed extraction of text, coordinates, and confidence scores
- **Vertical Text Support**: Automatic detection of vertical Japanese text (縦書き)
- **Multiple Languages**: Support for Japanese, English, Chinese, Korean, and more via BCP47 language codes

## Prerequisites

- Python 3.12 or higher
- [uv](https://github.com/astral-sh/uv) package manager
- Google Cloud Platform account with Vision API enabled
- Service account credentials (JSON key file)

## Setup

### 1. Install Dependencies

```bash
# Clone the repository
git clone https://github.com/marevol/cloud-vision-api-ocr-example.git
cd cloud-vision-api-ocr-example

# Install dependencies
uv sync
```

### 2. Setup Google Cloud

1. **Create a Google Cloud Project**
   - Go to [Google Cloud Console](https://console.cloud.google.com/)
   - Create a new project or select an existing one

2. **Enable Vision API**
   - Navigate to "APIs & Services" > "Library"
   - Search for "Cloud Vision API"
   - Click "Enable"

3. **Create Service Account**
   - Go to "IAM & Admin" > "Service Accounts"
   - Click "Create Service Account"
   - Enter a name (e.g., "vision-api-user")
   - Click "Create and Continue"
   - Grant role: "Cloud Vision AI User" or "Owner"
   - Click "Continue" and "Done"

4. **Download Credentials**
   - Click on the created service account
   - Go to "Keys" tab
   - Click "Add Key" > "Create new key"
   - Select "JSON" format
   - Download the JSON key file

### 3. Set Environment Variable

```bash
# Linux/macOS
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/your/credentials.json"

# Windows (PowerShell)
$env:GOOGLE_APPLICATION_CREDENTIALS="C:\path\to\your\credentials.json"
```

Or create a `.env` file in the project root:

```bash
GOOGLE_APPLICATION_CREDENTIALS=/path/to/your/credentials.json
```

## Usage

### Basic Usage

```bash
uv run ocr \
  --input pics/image.jpg \
  --output output/result.json \
  --annotated output/annotated.jpg
```

### Examples

```bash
# Japanese text (default)
uv run ocr --input pics/japanese.jpg --output output/jp.json --annotated output/jp.jpg

# English text with TEXT_DETECTION
uv run ocr --input pics/sign.jpg --output output/sign.json --annotated output/sign.jpg --language en --ocr-type text

# Verbose mode
uv run ocr --input pics/test.jpg --output output/test.json --annotated output/test.jpg --verbose

# Word-level boxes only
uv run ocr --input pics/doc.jpg --output output/doc.json --annotated output/doc.jpg --box-level word
```

## Command-Line Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--input` | FILE | *required* | Input image file path |
| `--output` | FILE | *required* | Output JSON file path |
| `--annotated` | FILE | *required* | Annotated image output path |
| `--language` | CODE | `ja` | BCP47 language code (`ja`, `en`, `auto`, etc.) |
| `--ocr-type` | CHOICE | `document` | Detection type: `text` or `document` |
| `--box-level` | CHOICE | `both` | Bounding boxes: `word`, `character`, or `both` |
| `-v, --verbose` | FLAG | `false` | Enable verbose output |

## Output Format

### JSON Output

```json
{
  "metadata": {
    "ocr_type": "document",
    "language": "ja",
    "processing_time_ms": 1234.56,
    "overall_confidence": 0.95,
    "word_count": 10,
    "character_count": 50
  },
  "extracted_text": {
    "full_text": "春はあけぼの...",
    "lines": ["春はあけぼの", "..."]
  },
  "word_level_annotations": [...],
  "character_level_annotations": [...]
}
```

### Annotated Image

- **Red boxes**: Word-level bounding boxes
- **Blue boxes**: Character-level bounding boxes

## Python API

```python
from pathlib import Path
from ocr_tool import OCRProcessor, ImageAnnotator, OCRResultSerializer

# Initialize and process
processor = OCRProcessor(language="ja", ocr_type="document")
response, time_ms = processor.process_image(Path("input.jpg"))

# Extract data
text = processor.extract_text(response)
words = processor.extract_word_level_data(response)
chars = processor.extract_character_level_data(response)

# Create annotated image
annotator = ImageAnnotator(box_level="both")
annotator.annotate_image(Path("input.jpg"), Path("output.jpg"), words, chars)

# Save JSON
serializer = OCRResultSerializer()
serializer.serialize_to_file(
    Path("output.json"), response, words, chars,
    time_ms, "ja", "document", text,
    processor.get_confidence_scores(response)
)
```

## Troubleshooting

### Authentication Error

If you see `Google Cloud credentials not configured`:

1. Verify the JSON key file exists at the specified path
2. Check the `GOOGLE_APPLICATION_CREDENTIALS` environment variable is set correctly
3. Ensure the service account has the necessary permissions
4. Verify Vision API is enabled in your GCP project

### OCR Type Comparison

- **TEXT_DETECTION**: For sparse text (signs, labels, etc.)
- **DOCUMENT_TEXT_DETECTION**: For dense text (documents, pages, etc.)

## Development

```bash
# Install development dependencies
uv sync --extra dev

# Run tests
uv run pytest

# Run tests with coverage
uv run pytest --cov=ocr_tool --cov-report=html
```

## Project Structure

```
cloud-vision-api-ocr-example/
├── src/ocr_tool/          # Source code
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── ocr.py
│   ├── annotator.py
│   ├── json_output.py
│   └── utils.py
├── tests/                 # Test suite
├── pyproject.toml         # Project configuration
├── LICENSE                # Apache License 2.0
└── README.md              # This file
```

## Pricing

Google Cloud Vision API pricing:
- **Free tier**: 1,000 units/month
- **Paid**: $1.50 per 1,000 units (up to 5M units/month)

See [Vision API Pricing](https://cloud.google.com/vision/pricing) for details.

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Links

- [Google Cloud Vision API](https://cloud.google.com/vision)
- [uv Package Manager](https://github.com/astral-sh/uv)
