
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
ICCAD1_DIR = BASE_DIR.parent.parent / "iccad-official" / "iccad1"

SPLITS = [
    ("train", 1, ICCAD1_DIR / "train" / "train_hs"),
    ("train", 0, ICCAD1_DIR / "train" / "train_nhs"),
    ("test", 1, ICCAD1_DIR / "test" / "test_hs"),
    ("test", 0, ICCAD1_DIR / "test" / "test_nhs"),
]

def main() -> None:
    rows = []
    for split, label, folder in SPLITS:
        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")
        for img_path in sorted(folder.glob("*.png")):
            rows.append({
                "path": str(img_path.resolve()),
                "file": img_path.name,
                "split": split,
                "label": label,
            })

        img = Image.open(
            os.path.join(testfolder_hs, filename)
        ).convert("L")

        pixels = np.array(img).flatten()

        data.append(pixels)

columns = [f"pixel{i}" for i in range(1200*1200)]

df = pd.DataFrame(data, columns=columns)

df.to_csv("dataset.csv", index=False)

print("Dataset shape:", df.shape)
