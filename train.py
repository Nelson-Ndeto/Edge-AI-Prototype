"""Training script for a lightweight image classifier.
Usage:
    python train.py --data_dir data --epochs 10 --batch_size 32
Expects data organized as:
    data/train/<class>/*.jpg
    data/val/<class>/*.jpg
Saves a Keras SavedModel to ./saved_model
"""
import tensorflow as tf
from tensorflow.keras import layers, models
import argparse
import os

def build_model(num_classes, input_shape=(160,160,3)):
    # MobileNetV2 feature extractor (small and efficient)
    base = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights=None, pooling='avg')
    x = base.output
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs=base.input, outputs=outputs)
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--img_size', type=int, default=160)
    args = parser.parse_args()

    train_dir = os.path.join(args.data_dir, 'train')
    val_dir = os.path.join(args.data_dir, 'val')

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        val_dir,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print('Classes:', class_names)

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    model = build_model(num_classes, input_shape=(args.img_size, args.img_size, 3))
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    # Save model
    os.makedirs('saved_model', exist_ok=True)
    model.export('saved_model')
    print('Saved model to ./saved_model')

    # Save class names
    with open('class_names.txt', 'w') as f:
        f.write('\n'.join(class_names))

if __name__ == '__main__':
    main()
