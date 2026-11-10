"""data loading for Fashion-MNIST (or MNIST)."""


from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import CONFIG, DATA_DIR, device


def get_loaders():
    DS = getattr(datasets, CONFIG["dataset"])
    tfm = transforms.ToTensor()
    train_ds = DS(str(DATA_DIR), train=True, download=True, transform=tfm)
    test_ds = DS(str(DATA_DIR), train=False, download=True, transform=tfm)
    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=CONFIG["batch_size"], shuffle=False)
    return train_loader, test_loader


def prep(x):
    x = x.to(device)
    return (x > 0.5).float() if CONFIG["decoder"] == "bernoulli" else x
