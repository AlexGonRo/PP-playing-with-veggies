import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler
from torchvision import datasets, transforms
import numpy as np
from sklearn.model_selection import KFold
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
from datetime import datetime


class VeggieCNN(nn.Module):
    """Custom CNN architecture for vegetable classification"""

    def __init__(self, num_classes=15):
        super().__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1, stride=1, dilation=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1, dilation=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=1, dilation=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1, stride=1, dilation=1)

        # Batch normalization
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)

        # Pooling and activation
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

        # Fully connected layers
        self.fc1 = nn.Linear(256 * 14 * 14, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, x):
        # Conv blocks
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = self.pool(self.relu(self.bn4(self.conv4(x))))

        # Flatten
        x = x.view(x.size(0), -1)

        # Fully connected layers
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        x = self.fc3(x)

        return x


def get_data_transforms():
    """Define data augmentation and normalization transforms"""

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
    """Train for one epoch"""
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
    """Validate the model"""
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


def plot_metrics(fold_results, save_dir='results'):
    """Plot training metrics across folds"""
    os.makedirs(save_dir, exist_ok=True)

    # Plot accuracy
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    for i, fold_data in enumerate(fold_results):
        plt.plot(fold_data['train_acc'], label=f'Fold {i+1}', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Training Accuracy (%)')
    plt.title('Training Accuracy Across Folds')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    for i, fold_data in enumerate(fold_results):
        plt.plot(fold_data['val_acc'], label=f'Fold {i+1}', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy (%)')
    plt.title('Validation Accuracy Across Folds')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'accuracy_plots.png'))
    print(f"Plots saved to {save_dir}/accuracy_plots.png")
    plt.close()


def main():
    # Configuration
    DATA_DIR = 'resources/train'
    BATCH_SIZE = 32
    NUM_EPOCHS = 20
    LEARNING_RATE = 0.001
    NUM_FOLDS = 5 
    EARLY_STOPPING_PATIENCE = 5
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Using device: {DEVICE}")
    print(f"Loading dataset from: {DATA_DIR}")

    # Get transforms
    train_transform, val_transform = get_data_transforms()

    # Load dataset (does not load all images into memory)
    dataset = datasets.ImageFolder(root=DATA_DIR)
    num_classes = len(dataset.classes)
    print(f"\nDataset loaded!")
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {dataset.classes}")
    print(f"Total images: {len(dataset)}")

    # K-Fold Cross Validation
    kfold = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)
    fold_results = []
    saved_models = []  # [(val_acc, file_path), ...] max 2 entries

    print(f"\nStarting {NUM_FOLDS}-Fold Cross Validation")
    print("=" * 70)

    for fold, (train_ids, val_ids) in enumerate(kfold.split(dataset)):
        print(f"\nFOLD {fold + 1}/{NUM_FOLDS}")
        print("-" * 70)

        # Split train into 80/20
        np.random.shuffle(train_ids)
        split_point = int(0.8 * len(train_ids))
        train_subset = train_ids[:split_point]
        val_subset = train_ids[split_point:]

        print(f"Training samples: {len(train_subset)}")
        print(f"Validation samples: {len(val_subset)}")

        # Create data loaders
        train_dataset = datasets.ImageFolder(root=DATA_DIR, transform=train_transform)
        val_dataset = datasets.ImageFolder(root=DATA_DIR, transform=val_transform)

        train_sampler = SubsetRandomSampler(train_subset)
        val_sampler = SubsetRandomSampler(val_subset)

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                                 sampler=train_sampler, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                               sampler=val_sampler, num_workers=0)

        # Initialize model
        model = VeggieCNN(num_classes=num_classes).to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                         factor=0.5, patience=3)

        # Training
        fold_train_acc = []
        fold_val_acc = []
        fold_train_loss = []
        fold_val_loss = []
        best_val_acc = 0.0
        epochs_without_improvement = 0

        for epoch in range(NUM_EPOCHS):
            print(f"\nEpoch [{epoch+1}/{NUM_EPOCHS}]")

            # Train
            train_loss, train_acc = train_epoch(model, train_loader, criterion,
                                               optimizer, DEVICE)

            # Validate
            val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

            # Learning rate scheduling
            scheduler.step(val_loss)

            # Store metrics
            fold_train_acc.append(train_acc)
            fold_val_acc.append(val_acc)
            fold_train_loss.append(train_loss)
            fold_val_loss.append(val_loss)

            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

            # Track best accuracy for this fold (saved to disk after fold completes)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                epochs_without_improvement = 0
                print(f"✓ New best for fold {fold+1} (Val Acc: {val_acc:.2f}%)")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                    print(f"Early stopping: no improvement for {EARLY_STOPPING_PATIENCE} epochs")
                    break

        # Store fold results
        fold_results.append({
            'fold': fold + 1,
            'train_acc': fold_train_acc,
            'val_acc': fold_val_acc,
            'train_loss': fold_train_loss,
            'val_loss': fold_val_loss,
            'best_val_acc': best_val_acc
        })

        # Save model to disk if it's in the top 2 so far
        os.makedirs('models', exist_ok=True)
        if len(saved_models) < 2:
            save_path = f'models/best_model_{len(saved_models)+1}.pth'
            torch.save(model.state_dict(), save_path)
            saved_models.append((best_val_acc, save_path))
            print(f"✓ Saved model (Val Acc: {best_val_acc:.2f}%) → {save_path}")
        else:
            worst_idx = 0 if saved_models[0][0] < saved_models[1][0] else 1
            if best_val_acc > saved_models[worst_idx][0]:
                old_path = saved_models[worst_idx][1]
                os.remove(old_path)
                torch.save(model.state_dict(), old_path)
                saved_models[worst_idx] = (best_val_acc, old_path)
                print(f"✓ Replaced worst model (Val Acc: {best_val_acc:.2f}%) → {old_path}")

        print(f"\nFold {fold + 1} completed. Best Val Acc: {best_val_acc:.2f}%")

    # Summary
    print("\n" + "=" * 70)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 70)

    avg_val_acc = np.mean([fold['best_val_acc'] for fold in fold_results])
    std_val_acc = np.std([fold['best_val_acc'] for fold in fold_results])

    for fold_data in fold_results:
        print(f"Fold {fold_data['fold']}: Best Val Acc = {fold_data['best_val_acc']:.2f}%")

    print(f"\nAverage Validation Accuracy: {avg_val_acc:.2f}% (±{std_val_acc:.2f}%)")

    # Plot results
    plot_metrics(fold_results)

    print("\nTraining completed!")
    print(f"Models saved in: models/")
    print(f"Results saved in: results/")


if __name__ == '__main__':
    main()
