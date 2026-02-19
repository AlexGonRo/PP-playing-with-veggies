import torch
from torch.utils.data import DataLoader, SubsetRandomSampler
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import os

def get_data_transforms():
    """Define data augmentation and normalization transforms."""

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""

    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in tqdm(dataloader, desc='Training', leave=False):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """Validate the model."""

    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc='Validation', leave=False):
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def create_fold_loaders(data_dir, num_folds, train_ids, train_transform, val_transform, batch_size):
    """Create train/val data loaders"""

    train_dataset_percentage = 0.8
    if num_folds > 1:
        train_dataset_percentage = num_folds - 1 / num_folds

    np.random.shuffle(train_ids)
    split_point = int(train_dataset_percentage * len(train_ids))
    train_subset = train_ids[:split_point]
    val_subset = train_ids[split_point:]

    print(f"Training samples: {len(train_subset)}")
    print(f"Validation samples: {len(val_subset)}")

    train_dataset = datasets.ImageFolder(root=data_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=data_dir, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                             sampler=SubsetRandomSampler(train_subset), num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                           sampler=SubsetRandomSampler(val_subset), num_workers=0)

    return train_loader, val_loader


def save_top_model(model, best_val_acc, saved_model, model_name, models_dir='models'):
    """Save model to disk if it's the best one so far.

    Args:
        model: The trained model
        best_val_acc: Best validation accuracy for this fold
        saved_model: (val_acc, file_path) tuple, with info about the best model saved so far
        model_name: Filename name
        models_dir: Directory to save models in
    """
    os.makedirs(models_dir, exist_ok=True)

    if best_val_acc > saved_model[0]:
        os.remove(saved_model[1])
        save_path = f'{models_dir}/{model_name}'
        torch.save(model.state_dict(), save_path)
        saved_model = (best_val_acc, save_path)
        print(f"* Replaced worst model (Val Acc: {best_val_acc:.2f}%) → {save_path}")


def print_cv_training_summary(fold_results):
    """Print cross-validation summary."""

    print("\n" + "=" * 70)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 70)

    avg_val_acc = np.mean([fold['best_val_acc'] for fold in fold_results])
    std_val_acc = np.std([fold['best_val_acc'] for fold in fold_results])

    for fold_data in fold_results:
        print(f"Fold {fold_data['fold']}: Best Val Acc = {fold_data['best_val_acc']:.2f}%")

    print(f"\nAverage Validation Accuracy: {avg_val_acc:.2f}% (±{std_val_acc:.2f}%)")


def plot_metrics(fold_results, save_dir='results', filename='accuracy_plots.png', title_prefix=''):
    """Plot training metrics across folds."""

    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    for i, fold_data in enumerate(fold_results):
        plt.plot(fold_data['train_acc'], label=f'Fold {i+1}', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Training Accuracy (%)')
    plt.title(f'{title_prefix}Training Accuracy Across Folds')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    for i, fold_data in enumerate(fold_results):
        plt.plot(fold_data['val_acc'], label=f'Fold {i+1}', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy (%)')
    plt.title(f'{title_prefix}Validation Accuracy Across Folds')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path)
    print(f"Plots saved to {save_path}")
    plt.close()
