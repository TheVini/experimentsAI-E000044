"""SVHN (cropped digits, 32x32), train split 73 257 images, test split 26 032 images; the 'extra' split is not used.
Per-channel normalisation with the mean and std of the train split. Augmentation: random crop from the 4-pixel reflect-padded image (NO horizontal flip: digits are not mirror-symmetric)."""
from pathlib import Path
import torch
import torchvision

DATA = Path(__file__).resolve().parents[1] / "data"


def load(device):
    out = {}
    stats = None
    for split in ("train", "test"):
        ds = torchvision.datasets.SVHN(DATA, split=split, download=True)
        x = torch.from_numpy(ds.data).float().div(255)          # (N, 3, 32, 32)
        if stats is None:
            stats = (x.mean(dim=(0, 2, 3), keepdim=True), x.std(dim=(0, 2, 3), keepdim=True))
        x = ((x - stats[0]) / stats[1]).to(device)
        y = torch.from_numpy(ds.labels).long().to(device)       # 0..9 (digit 0 is label 0)
        out[split] = (x, y)
    return out


def augment(x, gen, level="std"):
    """Random crop (4 px reflect padding), on GPU."""
    b = x.shape[0]
    xp = torch.nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (b,), device=x.device, generator=gen)
    j = torch.randint(0, 9, (b,), device=x.device, generator=gen)
    idx = torch.arange(32, device=x.device)
    rows = (i.view(-1, 1) + idx).view(b, 1, 32, 1).expand(b, 3, 32, 40)
    xp = xp.gather(2, rows)
    cols = (j.view(-1, 1) + idx).view(b, 1, 1, 32).expand(b, 3, 32, 32)
    return xp.gather(3, cols)
