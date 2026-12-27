import time
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)

LINE = "-" * 80 + "\n"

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
    # plt.show()
    plt.close(fig)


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
    # plt.show()
    plt.close(fig)


# ---------- Part 3: CNN ----------
class CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 10)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# ---------- Part 4: analysis ----------
def predict_all(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """Return (true labels, predicted labels) as numpy arrays."""
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for xb, yb in loader:
            y_true.append(yb.numpy())
            y_pred.append(model(xb).argmax(dim=1).numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def evaluate_shifted(model: nn.Module, loader: DataLoader, shift: int = 3) -> float:
    """Accuracy when every image is shifted `shift` pixels to the right."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb_shifted = torch.roll(xb, shifts=shift, dims=-1)
            preds = model(xb_shifted).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += len(xb)
    return correct / total


def plot_filters(my_cnn_model):
    w = my_cnn_model.features[0].weight.detach()  # shape (16, 1, 3, 3)
    m = w.abs().max().item()  # maximum value in the filter/weight matrices
    fig, axes = plt.subplots(
        2, 8, figsize=(10, 3), layout="constrained"
    )  # 2 x 8 images
    for i, (ax, f) in enumerate(zip(axes.ravel(), w)):
        im = ax.imshow(f[0], cmap="bwr", vmin=-m, vmax=m)
        ax.set_title(f"Filter {i}", fontsize=9)
        ax.axis("off")
    fig.suptitle("First Conv2d layer filters (3×3)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="weight")
    fig.savefig("cnn_filters.png", dpi=120)
    # plt.show()
    plt.close(fig)


if __name__ == "__main__":
    train_loader, val_loader, test_loader = load_data()
    xsamples, ysamples = next(iter(train_loader))
    show_some_images(5, 4, xsamples, ysamples)
    y_train = train_loader.dataset.tensors[1]
    counts = torch.bincount(y_train, minlength=len(CLASSES))
    for name, count in zip(CLASSES, counts):
        print(f"{name}: {count.item()}")

    # MLP
    torch.manual_seed(SEED)
    mlp = MLP()
    mlp_hist, mlp_time = fit(
        mlp, train_loader, val_loader, epochs=10, learning_rate=1e-3
    )
    plot_curves(mlp_hist, "MLP")
    print(f"MLP parameters: {count_parameters(mlp)}, training time: {mlp_time:.1f}s")

    # CNN
    torch.manual_seed(SEED)
    # print the tensor shapes after each layer in the model
    x = xsamples[:1]
    for layer in [*CNN().features, *CNN().classifier]:
        x = layer(x)
        print(f"{type(layer).__name__:10s} -> {tuple(x.shape)}")

    the_cnn = CNN()
    hist, secs = fit(the_cnn, train_loader, val_loader, epochs=10, learning_rate=1e-3)
    print(f"CNN parameters: {count_parameters(the_cnn)}, training time: {secs:.1f}s")
    print(
        f"final training accuracy {hist['train_acc'][-1]:.3f}, ",
        f"final val acc {hist['val_acc'][-1]:.3f}, lowest val loss at epoch {int(np.argmin(hist['val_loss'])) + 1}",
    )
    plot_curves(hist, "CNN")

    # comparing test accuracy of both models
    print(f"{LINE}MLP/CNN comparison pretrained\n{LINE}")
    loss_fn = nn.CrossEntropyLoss()
    mlp_test_loss, mlp_test_acc = evaluate(mlp, test_loader, loss_fn)
    cnn_test_loss, cnn_test_acc = evaluate(the_cnn, test_loader, loss_fn)
    results = [
        (
            "MLP",
            count_parameters(mlp),
            mlp_time,
            max(mlp_hist["val_acc"]),
            mlp_test_acc,
        ),
        ("CNN", count_parameters(the_cnn), secs, max(hist["val_acc"]), cnn_test_acc),
    ]
    print(
        f"| {'Model':<5} | {'Parameters':>10} | {'Training time (s)':>17} "
        f"| {'Best validation accuracy':>24} | {'Test accuracy':>13} |"
    )
    print(f"| {'-' * 5} | {'-' * 10} | {'-' * 17} | {'-' * 24} | {'-' * 13} |")
    for name, params, t, best_val, test_acc in results:
        print(
            f"| {name:<5} | {params:>10,} | {t:>17.1f} "
            f"| {best_val:>24.3f} | {test_acc:>13.3f} |"
        )

    # Confusion matrix
    print(f"{LINE}Confusion matrices\n{LINE}")
    for name, model in (("MLP", mlp), ("CNN", the_cnn)):
        y_true, y_pred = predict_all(model, test_loader)
        cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
        print(f"{name} confusion matrix:\n{cm}\n")

        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(
            ax=ax, cmap="Blues", colorbar=True, xticks_rotation="vertical"
        )
        ax.set_title(f"{name} confusion matrix (test set)")
        plt.tight_layout()
        fig.savefig(f"{name.lower()}_confusion_matrix.png", dpi=120)
        plt.close(fig)

        # Top 3 most frequent confusions (exclude diagonal i == j)
        errors = [
            (cm[i, j], i, j)
            for i in range(len(CLASSES))
            for j in range(len(CLASSES))
            if i != j
        ]
        errors.sort(reverse=True)
        print(f"{name} top 3 confusions:")
        for count, true_cls, pred_cls in errors[:3]:
            print(f"  true {CLASSES[true_cls]} -> pred {CLASSES[pred_cls]}: {count}")

        # Plot 4 misclassified test images
        X_test = test_loader.dataset.tensors[0]
        wrong_idx = np.where(y_true != y_pred)[0][:4]
        fig, axes = plt.subplots(1, 4, figsize=(10, 3))
        for ax, idx in zip(axes, wrong_idx):
            ax.imshow(X_test[idx].squeeze(0), cmap="gray_r")
            ax.set_title(f"True: {CLASSES[y_true[idx]]}\nPred: {CLASSES[y_pred[idx]]}")
            ax.axis("off")
        fig.suptitle(f"{name}: 4 misclassified test images")
        plt.tight_layout()
        fig.savefig(f"{name.lower()}_misclassified.png", dpi=120)
        plt.close(fig)

    # shifted images
    print(f"{LINE}Shifted test images (3 pixels right)\n{LINE}")
    mlp_shifted_acc = evaluate_shifted(mlp, test_loader, shift=3)
    cnn_shifted_acc = evaluate_shifted(the_cnn, test_loader, shift=3)
    print(
        f"MLP test accuracy (shifted +3 px): {mlp_shifted_acc:.3f} (was {mlp_test_acc:.3f})"
    )
    print(
        f"CNN test accuracy (shifted +3 px): {cnn_shifted_acc:.3f} (was {cnn_test_acc:.3f})"
    )

    plot_filters(the_cnn)

    print(f"{LINE}MLP/CNN comparison\n{LINE}")
    loss_fn = nn.CrossEntropyLoss()
    trained = {}
    rows = {}
    for name, make in (("MLP", MLP), ("CNN", CNN)):
        accs, secs_list = [], []
        for seed in range(3):
            torch.manual_seed(seed)
            model = make()
            _, secs = fit(
                model, train_loader, val_loader, epochs=10, learning_rate=1e-3
            )
            trained[(name, seed)] = model
            accs.append(evaluate(model, test_loader, loss_fn)[1])
            secs_list.append(secs)
        rows[name] = (
            count_parameters(model),
            np.mean(secs_list),
            np.mean(accs),
            np.std(accs),
        )
    print(
        f"{'model':5s} {'params':>7s} {'time [s]':>9s} {'test acc (mean +- std, 3 seeds)':>34s}"
    )
    for name, (p, s, m, sd) in rows.items():
        print(f"{name:5s} {p:7d} {s:9.1f} {m:20.3f} +- {sd:.3f}")
