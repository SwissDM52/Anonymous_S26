"""Shared, deterministic, class-stratified TinyImageNet-10 partition."""
from pathlib import Path
import random
import hashlib

SPLIT_SEED = 42


def build_partitions(root, wnids_file, seed=SPLIT_SEED):
    root = Path(root)
    wnids = Path(wnids_file).read_text().split()
    if len(wnids) != 10 or len(set(wnids)) != 10:
        raise ValueError('Expected exactly 10 distinct WNIDs')
    parts = {k: [] for k in ('protect', 'finetune', 'test')}
    rng = random.Random(seed)
    for label, wnid in enumerate(wnids):
        folder = root / 'train' / wnid / 'images'
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ('.jpeg', '.jpg', '.png'))
        if len(files) != 500:
            raise ValueError(f'{wnid}: expected 500 images, got {len(files)}')
        rng.shuffle(files)
        for key, subset in zip(parts, (files[:250], files[250:400], files[400:])):
            parts[key].extend((str(p), label) for p in subset)
    sets = [set(p for p, _ in v) for v in parts.values()]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i+1, 3)):
        raise RuntimeError('Overlapping partitions')
    digest = hashlib.sha256('\n'.join(f'{k}:{Path(p).relative_to(root).as_posix()}:{y}' for k,v in parts.items() for p,y in v).encode()).hexdigest()
    print(f'TinyImageNet split seed={seed}: ' + ', '.join(f'{k}={len(v)}' for k,v in parts.items()))
    print('Split SHA256:', digest)
    return parts, digest


def find_data_root():
    for root in (Path('./data/tiny-imagenet-200'), Path('./tiny-imagenet-200')):
        if (root / 'train').is_dir():
            return root
    raise FileNotFoundError('Extract TinyImageNet into ./data/tiny-imagenet-200 or ./tiny-imagenet-200 first')


def load_split(role, transform, seed=SPLIT_SEED):
    from torch.utils.data import Dataset
    from PIL import Image
    parts, digest = build_partitions(find_data_root(), Path(__file__).resolve().with_name('tiny10_wnids.txt'), seed)
    # Dataset class is module-level below for multiprocessing compatibility.
    return Tiny10Partition(parts[role], transform, digest)


class Tiny10Partition:
    def __init__(self, samples, transform, digest):
        self.samples = samples
        self.transform = transform
        self.split_digest = digest

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, label
