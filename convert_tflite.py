"""Convert a saved Keras SavedModel to TensorFlow Lite.
Usage:
    python convert_tflite.py --model_path saved_model --output_model model.tflite
"""
import tensorflow as tf
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--model_path', type=str, default='saved_model')
parser.add_argument('--output_model', type=str, default='model.tflite')
args = parser.parse_args()

converter = tf.lite.TFLiteConverter.from_saved_model(args.model_path)
# Optimize for size and latency for Edge
converter.optimizations = [tf.lite.Optimize.DEFAULT]
try:
    tflite_model = converter.convert()
    with open(args.output_model, 'wb') as f:
        f.write(tflite_model)
    print('TFLite model written to', args.output_model)
except Exception as e:
    print('Conversion failed:', e)
