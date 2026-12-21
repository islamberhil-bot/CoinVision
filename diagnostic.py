import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from train import resize_image, read_annotations

path = sorted(Path("data/train").glob("*.jpg"))[0]

with Image.open(path) as im:
    print("Original size:", im.size)
    print("EXIF orientation:", im.getexif().get(274, 1))

methods = {
    "OpenCV default": cv2.IMREAD_COLOR,
    "Ignore EXIF": cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
}

plt.figure(figsize=(12, 6))

for i, (name, flag) in enumerate(methods.items(), 1):
    image = resize_image(cv2.imread(str(path), flag))
    h, w = image.shape[:2]

    boxes = read_annotations(path.with_suffix(".xml"), w, h)

    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(
            image, (int(x1), int(y1)),
            (int(x2), int(y2)), (0,255,0), 2
        )

    plt.subplot(1, 2, i)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(name)
    plt.axis("off")

plt.tight_layout()
plt.show()
