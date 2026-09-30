#!/bin/bash
# Script to take tokenized URL and untar into data/raw/

if [ -z "$1" ]; then
    echo "Usage: $0 <tokenized_url>"
    exit 1
fi

URL=$1
DATA_DIR="data/raw/idd_aw"

mkdir -p "$DATA_DIR"

echo "Downloading IDD-AW from $URL..."
# wget -O idd_aw.tar.gz "$URL"
# echo "Extracting..."
# tar -xzf idd_aw.tar.gz -C "$DATA_DIR"
# rm idd_aw.tar.gz

echo "Done (Simulation)."
