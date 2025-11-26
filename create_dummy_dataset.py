"""Create a tiny synthetic dataset for quick testing.
Produces data/train/{plastic,paper} and data/val/{plastic,paper}
with simple colored rectangular images to simulate classes.
"""
from PIL import Image, ImageDraw
import os, random

def make_image(path, color):
    img = Image.new('RGB', (160,160), color=(255,255,255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30,30,130,130], fill=color)
    img.save(path)

def create_split(base, cls, color, n):
    d = os.path.join(base, cls)
    os.makedirs(d, exist_ok=True)
    for i in range(n):
        make_image(os.path.join(d, f"{cls}_{i}.jpg"), color)

if __name__ == '__main__':
    for split,n,color in [('train',20,(10,120,240)), ('val',8,(240,120,10))]:
        for cls, col in [('plastic', (10,120,240)), ('paper', (240,120,10))]:
            create_split(os.path.join('data', split), cls, col, 20 if split=='train' else 8)
    print("Dummy dataset created in ./data (train/val with classes 'plastic' and 'paper')")
