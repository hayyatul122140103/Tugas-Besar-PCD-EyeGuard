import sys
from pathlib import Path
import numpy as np, cv2, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _eye(open_, rng, size=80):
    img = np.full((size, size), int(rng.randint(120, 200)), np.uint8)
    cv2.ellipse(img, (size // 2, size // 2), (28, 12 if open_ else 2), 0, 0, 360, int(rng.randint(10, 50)), -1)
    if open_:
        cv2.circle(img, (size // 2, size // 2), 7, 0, -1)
    noise = rng.normal(0, 8, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory):
    """Dataset sintetis berstruktur seperti Kaggle Drowsiness_dataset (train/Closed, Open, yawn, no_yawn)."""
    root = tmp_path_factory.mktemp("Dataset")
    rng = np.random.RandomState(0)
    for cls, op in (("Closed", False), ("Open", True)):
        d = root / "train" / cls; d.mkdir(parents=True)
        for i in range(60):
            cv2.imwrite(str(d / f"{i}.png"), _eye(op, rng))
    for cls in ("yawn", "no_yawn"):
        d = root / "train" / cls; d.mkdir(parents=True)
        for i in range(5):
            cv2.imwrite(str(d / f"{i}.png"), rng.randint(0, 255, (80, 80), np.uint8))
    return root
