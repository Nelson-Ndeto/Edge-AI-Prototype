"""Run inference using a TFLite model on a single image.
Usage:
    python tflite_infer.py --model model.tflite --img_path example.jpg
"""
import numpy as np
from PIL import Image
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, required=True)
parser.add_argument('--img_path', type=str, required=True)
parser.add_argument('--img_size', type=int, default=160)
args = parser.parse_args()

# Load class names if present
try:
    with open('class_names.txt','r') as f:
        class_names = [l.strip() for l in f.readlines() if l.strip()]
except:
    class_names = None

import tensorflow as tf

interpreter = tf.lite.Interpreter(model_path=args.model)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

img = Image.open(args.img_path).convert('RGB').resize((args.img_size, args.img_size))
x = np.array(img).astype('float32')
x = x / 255.0
x = np.expand_dims(x, axis=0)

interpreter.set_tensor(input_details[0]['index'], x)
interpreter.invoke()
out = interpreter.get_tensor(output_details[0]['index'])[0]
pred_idx = int(out.argmax())
conf = float(out[pred_idx])

if class_names:
    print(f'Prediction: {class_names[pred_idx]} ({conf:.3f})')
else:
    print(f'Predicted index: {pred_idx} ({conf:.3f})')
