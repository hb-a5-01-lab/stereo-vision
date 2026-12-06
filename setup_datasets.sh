#!/usr/bin/env bash

set -euo pipefail

DATASETS_DIR="datasets"
INPUT_DIR="$DATASETS_DIR/input_data"
GROUND_TRUTH_DIR="$DATASETS_DIR/ground_truth"

INPUT_URL="https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-GT0-F.zip"
GROUND_TRUTH_URL="https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-F.zip"

mkdir -p "$INPUT_DIR" "$GROUND_TRUTH_DIR"

download_and_extract() {
	local url="$1"
	local destination="$2"
	local archive="$destination/dataset.zip"

	echo "Downloading: $url"
	curl -fL --progress-bar "$url" -o "$archive"

	echo "Extracting into: $destination"
	unzip -q "$archive" -d "$destination"

	rm "$archive"

	echo "Completed: $destination"
}

download_and_extract "$INPUT_URL" "$INPUT_DIR"
download_and_extract "$GROUND_TRUTH_URL" "$GROUND_TRUTH_DIR"

echo "All datasets downloaded and extracted successfully."
