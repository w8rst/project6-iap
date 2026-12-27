import time
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)

CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


# ---------- Part 1: data ----------
def load_data(batch_size: int = 128) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return train_loader, val_loader, test_loader.
    50,000 / 10,000 train/validation split with a fixed generator seed;
    normalize with mean and std computed on the training part only."""
    train_full = datasets.FashionMNIST("data", train=True, download=True)
    test_full = datasets.FashionMNIST("data", train=False, download=True)

    # work on tensors: much faster than a per-sample transform on a CPU
    X = train_full.data.float().div(255).unsqueeze(1)  # (60000, 1, 28, 28)
    y = train_full.targets
    X_test = test_full.data.float().div(255).unsqueeze(1)
    y_test = test_full.targets

    train_size = 50000
    val_size = 10000
    train_idx, val_idx = random_split(
        range(len(X)),
        [train_size, val_size],
        generator=torch.Generator().manual_seed(0),
    )
    train_idx, val_idx = list(train_idx), list(val_idx)

    # compute the mean and standard deviation on the training dataset
    mean, std = X[train_idx].mean().item(), X[train_idx].std().item()
    norm: Callable[[torch.Tensor], torch.Tensor] = lambda a: (a - mean) / std

    train_ds = TensorDataset(norm(X[train_idx]), y[train_idx])
    val_ds = TensorDataset(norm(X[val_idx]), y[val_idx])
    test_ds = TensorDataset(norm(X_test), y_test)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=1000),
        DataLoader(test_ds, batch_size=1000),
    )


def show_some_images(n_rows, n_cols, xsamples, ysamples):
    """Show n training images with their labels."""
    n = n_rows * n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2, n_rows * 2))
    for ax, img, label in zip(axes.ravel(), xsamples[:n], ysamples[:n]):
        ax.imshow(img.squeeze(0), cmap="gray_r")  # (1, 28, 28) -> (28, 28)
        ax.set_title(CLASSES[label.item()])
        ax.axis("off")
    plt.tight_layout()
    fig.savefig("example_images.png", dpi=120)
    plt.show()


# ---------- Part 2: MLP and training code ----------
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
) -> tuple[float, float]:
    """One pass over the training data. Return (mean loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for xb, yb in loader:
        optimizer.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()

        batch_size = len(xb)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == yb).sum().item()
        total += batch_size

    return total_loss / total, correct / total


def evaluate(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module
) -> tuple[float, float]:
    """Return (mean loss, accuracy) without gradient computation
    (this will be used for the validation set)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            loss = loss_fn(logits, yb)

            batch_size = len(xb)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += batch_size

    return total_loss / total, correct / total


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 10,
    learning_rate: float = 1e-3,
) -> tuple[dict[str, list[float]], float]:
    """Provided: identical training procedure for every model."""
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    start = time.time()
    for epoch in range(epochs):
        tl, ta = train_one_epoch(model, train_loader, optimizer, loss_fn)
        vl, va = evaluate(model, val_loader, loss_fn)
        for key, value in zip(history, (tl, ta, vl, va)):
            history[key].append(value)
        print(f"epoch {epoch + 1:2d}  train acc {ta:.3f}  val acc {va:.3f}")
    return history, time.time() - start


def plot_curves(history, title):
    """Show training and validation loss and acuracy. history is supposed to be
    a dictionary {"train_acc": [...], "val_acc": [...], "train_loss": [...],
    "val_loss": [...]} mapping each key to a list of numbers"""
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    for a, key in zip(ax, ("loss", "acc")):
        a.plot(history["train_" + key], label="train")
        a.plot(history["val_" + key], label="validation")
        a.set_title(f"{title}: {key}")
        a.set_xlabel("epoch")
        a.legend()
    plt.tight_layout()
    fig.savefig(f"{title.lower()}_curves.png", dpi=120)
    plt.show()


# ---------- Part 3: CNN ----------
class CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(32*7*7,64), nn.ReLU(), nn.Linear(64, 10))
# TODO: two conv blocks (conv, ReLU, max-pool), then Linear(..., 64), Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

# ---------- Part 4: analysis ----------
def predict_all(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """Return (true labels, predicted labels) as numpy arrays."""
    # TODO
    raise NotImplementedError


def evaluate_shifted(model: nn.Module, loader: DataLoader, shift: int = 3) -> float:
    """Accuracy when every image is shifted `shift` pixels to the right."""
    # TODO: use torch.roll on the image batch
    raise NotImplementedError


def plot_filters(my_cnn_model):
    w = my_cnn_model.features[0].weight.detach()  # shape (16, 1, 3, 3)
    m = w.abs().max()  # maximum value in the filter/weight matrices
    fig, axes = plt.subplots(2, 8, figsize=(10, 3))  # 2 x 8 images
    for ax, f in zip(axes.ravel(), w):
        ax.imshow(f[0], cmap="bwr", vmin=-m, vmax=m)
    # TODO complete


if __name__ == "__main__":
    train_loader, val_loader, test_loader = load_data()
    xsamples, ysamples = next(iter(train_loader))
    show_some_images(5, 4, xsamples, ysamples)
    y_train = train_loader.dataset.tensors[1]
    counts = torch.bincount(y_train, minlength=len(CLASSES))
    for name, count in zip(CLASSES, counts):
        print(f"{name}: {count.item()}")

    # TODO: train MLP and CNN with fit(), then run the analysis of Task 4
    torch.manual_seed(SEED)
    mlp = MLP()
    mlp_hist, mlp_time = fit(
        mlp, train_loader, val_loader, epochs=10, learning_rate=1e-3
    )
    plot_curves(mlp_hist, "MLP")
    print(f"MLP parameters: {count_parameters(mlp)}, training time: {mlp_time:.1f}s")

    # print the tensor shapes after each layer in the model
    x = xsamples[:1]
    for layer in [*CNN().features, *CNN().classifier]:
        x = layer(x)
        print(f"{type(layer).__name__:10s} -> {tuple(x.shape)}")

    # train the CNN once
    the_cnn = CNN()
    hist, secs = fit(the_cnn, train_loader, val_loader, epochs=10, learning_rate=1e-3)
    print(f"CNN: {count_parameters(mlp)} parameters")
    print(f"training time {secs:.1f} s")
    print(f"final training accuracy {hist['train_acc'][-1]:.3f}, ",
          f"final val acc {hist['val_acc'][-1]:.3f}, lowest val loss at epoch {int(np.argmin(hist['val_loss'])) + 1}")
    plot_curves(hist, "CNN training")
