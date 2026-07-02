#!/bin/bash
# Double-click this file in Finder to run the paraglider sim.
# It runs the sim, then opens the outputs folder.
cd "$(dirname "$0")" || exit 1
echo "Running paraglider sim..."
.venv/bin/python run.py
echo ""
echo "Opening outputs folder..."
open outputs
echo "Done. You can close this window."
