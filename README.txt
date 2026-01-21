# Industrial Defect Classifier GUI

A dual-stage AI dashboard for automated surface inspection.
- **YOLOv8** detects potential scratches.
- **ResNet-50** classifies them as Polishable, Non-Polishable (Reject), or Background (False Positive).

## Features
- **False Positive Filter:** Automatically ignores background noise.
- **Label Fixer:** Swap "Polish" vs "Background" labels if the AI gets confused.
- **Size Analysis:** Categorizes defects (Small/Medium/Critical) by pixel area.

## Installation
1. Install dependencies: `pip install -r requirements.txt`
2. Run the app: `python dashboard.py`