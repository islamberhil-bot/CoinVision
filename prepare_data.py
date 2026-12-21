from pathlib import Path
import shutil
import random
import xml.etree.ElementTree as ET

root = Path("data/cache")
images = sorted(root.rglob("*.jpg"))
annotations = {p.stem: p for p in root.rglob("*.xml")}

pairs = [(p, annotations[p.stem]) for p in images
         if p.stem in annotations]

random.Random(42).shuffle(pairs)

splits = {
    "train": pairs[:63],
    "val": pairs[63:77],
    "test": pairs[77:]
}

for split, items in splits.items():
    folder = Path("data") / split
    folder.mkdir(parents=True, exist_ok=True)

    total = 0

    for img, xml in items:
        shutil.copy2(img, folder / img.name)
        shutil.copy2(xml, folder / xml.name)

        tree = ET.parse(xml)
        total += len(tree.findall(".//object"))

    print(f"{split}: {len(items)} images, {total} objets")

print("\nTotal images associees:", len(pairs))

