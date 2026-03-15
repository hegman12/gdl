#!/bin/bash

# Ensure you are in the 'gdl' directory before running this script.

# Install dependencies
echo "Installing dependencies from requirements.txt..."
pip install -r requirements.txt

# Run the training script
echo "Starting training..."
python -m geometric_mlp.train
