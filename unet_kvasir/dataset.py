import os, cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import torch

IMG_SIZE = (128, 128)

image_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize([0.485], [0.229]),
])

def mask_transform(mask):
    mask = transforms.Resize(IMG_SIZE, interpolation=Image.NEAREST)(mask)
    mask = transforms.functional.pil_to_tensor(mask).squeeze(0)
    return torch.round(mask / 255.0).long()

def elastic_transform(image, mask, alpha_affine=10):
    rs = np.random.RandomState(None)
    shape = image.size[::-1]
    c = np.float32(shape) // 2
    s = min(shape) // 3
    pts1 = np.float32([c + s, [c[0] + s, c[1] - s], c - s])
    pts2 = pts1 + rs.uniform(-alpha_affine, alpha_affine, pts1.shape).astype(np.float32)
    M = cv2.getAffineTransform(pts1, pts2)
    im = cv2.warpAffine(np.array(image), M, shape[::-1], borderMode=cv2.BORDER_REFLECT_101)
    mk = cv2.warpAffine(np.array(mask), M, shape[::-1], borderMode=cv2.BORDER_REFLECT_101)
    return Image.fromarray(im), Image.fromarray(mk)

def hflip(i, m): return i.transpose(Image.FLIP_LEFT_RIGHT), m.transpose(Image.FLIP_LEFT_RIGHT)
def vflip(i, m): return i.transpose(Image.FLIP_TOP_BOTTOM), m.transpose(Image.FLIP_TOP_BOTTOM)
def hvflip(i, m): return vflip(*hflip(i, m))

AUGS = [elastic_transform, hflip, vflip, hvflip]

class KvasirDataset(Dataset):
    def __init__(self, pairs, augment=False):
        variants = range(len(AUGS) + 1) if augment else [0]
        self.items = [(p, a) for p in pairs for a in variants]

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        (ip, mp), a = self.items[idx]
        image = Image.open(ip).convert("RGB")
        mask = Image.open(mp).convert("L")
        if a > 0:
            image, mask = AUGS[a - 1](image, mask)
        return image_transform(image), mask_transform(mask)

def get_loaders(root, batch_size=16, num_workers=0, seed=42):
    img_dir, mask_dir = os.path.join(root, "images"), os.path.join(root, "masks")
    names = sorted(os.listdir(img_dir))
    pairs = [(os.path.join(img_dir, n), os.path.join(mask_dir, n)) for n in names]

    train_p, rest = train_test_split(pairs, test_size=0.3, random_state=seed)
    val_p, test_p = train_test_split(rest, test_size=0.5, random_state=seed)

    train_ds = KvasirDataset(train_p, augment=True)
    val_ds = KvasirDataset(val_p)
    test_ds = KvasirDataset(test_p)
    mk = lambda ds, sh: DataLoader(ds, batch_size=batch_size, shuffle=sh, num_workers=num_workers)
    return mk(train_ds, True), mk(val_ds, False), mk(test_ds, False), test_ds