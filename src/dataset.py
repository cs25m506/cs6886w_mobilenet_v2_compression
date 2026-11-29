"""CIFAR-10 data pipeline (normalisation + augmentation)."""
import torch
import torchvision
import torchvision.transforms as T

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def get_transforms(train=True, autoaugment=False, random_erasing=True):
    if not train:
        return T.Compose([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    tfs = [T.RandomCrop(32, padding=4, padding_mode="reflect"), T.RandomHorizontalFlip()]
    if autoaugment:
        tfs.append(T.AutoAugment(T.AutoAugmentPolicy.CIFAR10))
    tfs += [T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
    if random_erasing:  # Cutout-like occlusion, operates on the normalised tensor
        tfs.append(T.RandomErasing(p=0.5, scale=(0.02, 0.15), ratio=(0.3, 3.3), value=0))
    return T.Compose(tfs)


def _seed_worker(worker_id):
    import random
    import numpy as np
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def get_loaders(data_dir="./data", batch_size=128, num_workers=4, autoaugment=False,
                random_erasing=True, seed=42):
    train_set = torchvision.datasets.CIFAR10(data_dir, train=True, download=True,
                                             transform=get_transforms(True, autoaugment, random_erasing))
    test_set = torchvision.datasets.CIFAR10(data_dir, train=False, download=True,
                                            transform=get_transforms(False))
    g = torch.Generator()
    g.manual_seed(seed)
    pin = torch.cuda.is_available()
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True,
                                               num_workers=num_workers, pin_memory=pin, drop_last=True,
                                               worker_init_fn=_seed_worker, generator=g,
                                               persistent_workers=num_workers > 0)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=256, shuffle=False,
                                              num_workers=num_workers, pin_memory=pin)
    return train_loader, test_loader


def get_calib_loader(data_dir="./data", batch_size=128, num_batches=32, num_workers=2, seed=42):
    """Un-augmented subset of the *training* set used for activation-range calibration
    (the test set is never used for calibration)."""
    ds = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=get_transforms(False))
    g = torch.Generator()
    g.manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[: batch_size * num_batches].tolist()
    return torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=batch_size,
                                       shuffle=False, num_workers=num_workers)


def get_train_val_test_loaders(data_dir="./data", batch_size=128, num_workers=4, autoaugment=False,
                               random_erasing=True, seed=42, val_size=5000):
    """Deterministic 45k/5k train/val split (seeded); the best checkpoint is picked on VAL so the
    reported test accuracy is not biased by model selection on the test set."""
    full_aug = torchvision.datasets.CIFAR10(data_dir, train=True, download=True,
                                            transform=get_transforms(True, autoaugment, random_erasing))
    full_clean = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=get_transforms(False))
    test_set = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=get_transforms(False))
    g = torch.Generator(); g.manual_seed(seed)
    perm = torch.randperm(len(full_aug), generator=g).tolist()
    val_idx, tr_idx = perm[:val_size], perm[val_size:]
    pin = torch.cuda.is_available()
    mk = lambda ds, sh, bs, **kw: torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=sh,  # noqa: E731
                                                              num_workers=num_workers, pin_memory=pin, **kw)
    train = mk(torch.utils.data.Subset(full_aug, tr_idx), True, batch_size, drop_last=True,
               worker_init_fn=_seed_worker, generator=g, persistent_workers=num_workers > 0)
    val = mk(torch.utils.data.Subset(full_clean, val_idx), False, 256)
    return train, val, mk(test_set, False, 256)
