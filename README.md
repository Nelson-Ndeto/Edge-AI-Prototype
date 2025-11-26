# Edge AI Prototype

**Theme:** Pioneering Tomorrow’s AI Innovations  
**Project:** Edge AI prototype — lightweight image classifier (recyclable items example)

## What’s included
- `train.py` — training script (TensorFlow) that builds a lightweight CNN or MobileNetV2-based classifier.
- `convert_tflite.py` — converts the saved Keras model to TensorFlow Lite.
- `tflite_infer.py` — runs inference with the TFLite model on images.
- `create_dummy_dataset.py` — quickly creates a tiny synthetic dataset for testing/run-on-VSCode.
- `requirements.txt` — Python dependencies.
- `notebooks/EdgeAI_Prototype.ipynb` — Jupyter notebook template with same steps as `train.py`.
- `report/Report.md` — short report with accuracy, deployment steps, and ethical considerations.
- `.gitignore`

## Quick start (VS Code)
1. Clone or unzip this repo.
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # mac/linux
   .\.venv\Scripts\activate  # windows (powershell)
   ```
3. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
4. (Optional) Create a tiny dataset for testing:
   ```bash
   python create_dummy_dataset.py
   ```
   This creates `data/train/` and `data/val/` with two classes (`plastic`, `paper`).
5. Train the model:
   ```bash
   python train.py --data_dir data --epochs 5 --batch_size 16
   ```
6. Convert to TFLite:
   ```bash
   python convert_tflite.py --model_path saved_model --output_model model.tflite
   ```
7. Test inference:
   ```bash
   python tflite_infer.py --model model.tflite --img_path some_image.jpg
   ```

## Notes
- The code is written to be runnable on a local machine or Colab. For real datasets (Kaggle, etc.) arrange data in `data/train/<class>` and `data/val/<class>`.
- See `report/Report.md` for discussion of Edge AI benefits, deployment steps for Raspberry Pi, and ethical considerations.

