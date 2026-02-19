import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets
from sklearn.model_selection import KFold

from src.custom_nn.veggie_cnn import VeggieCNN
from src.utils import load_config
from src.training.train_utils import (
    get_data_transforms, train_epoch, validate,
    create_fold_loaders, save_top_model, print_cv_training_summary, plot_metrics
)

def main():
    # Configuration
    DATA_DIR = 'resources/train'
    BATCH_SIZE = 32
    NUM_EPOCHS = 20
    LEARNING_RATE = 0.001
    NUM_FOLDS = 5
    EARLY_STOPPING_PATIENCE = 5
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    file_config = load_config()
    VEGGIE_MODEL_DIR = file_config.get('VEGGIE_MODEL_DIR')
    VEGGIE_MODEL_NAME = file_config.get('VEGGIE_MODEL_NAME')
    VEGGIE_MODEL_RESULTS_DIR = file_config.get('VEGGIE_MODEL_RESULTS_DIR')

    print("=" * 70)
    print("VEGGIE CNN TRAINING")
    print("=" * 70)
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
    best_saved_model = (0, '') # (val_acc, file_path) tuple, with info about the best model saved so far

    print(f"\nStarting {NUM_FOLDS}-Fold Cross Validation")
    print("=" * 70)

    for fold, (train_ids, val_ids) in enumerate(kfold.split(dataset)):
        print(f"\nFOLD {fold + 1}/{NUM_FOLDS}")
        print("-" * 70)

        train_loader, val_loader = create_fold_loaders(
            DATA_DIR, NUM_FOLDS, train_ids, train_transform, val_transform, BATCH_SIZE
        )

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

            train_loss, train_acc = train_epoch(model, train_loader, criterion,
                                               optimizer, DEVICE)
            val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

            scheduler.step(val_loss)

            fold_train_acc.append(train_acc)
            fold_val_acc.append(val_acc)
            fold_train_loss.append(train_loss)
            fold_val_loss.append(val_loss)

            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                epochs_without_improvement = 0
                print(f"* New best for fold {fold+1} (Val Acc: {val_acc:.2f}%)")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                    print(f"Early stopping: no improvement for {EARLY_STOPPING_PATIENCE} epochs")
                    break

        fold_results.append({
            'fold': fold + 1,
            'train_acc': fold_train_acc,
            'val_acc': fold_val_acc,
            'train_loss': fold_train_loss,
            'val_loss': fold_val_loss,
            'best_val_acc': best_val_acc
        })

        save_top_model(model, best_val_acc, best_saved_model, VEGGIE_MODEL_NAME, VEGGIE_MODEL_DIR)
        print(f"\nFold {fold + 1} completed. Best Val Acc: {best_val_acc:.2f}%")

    print_cv_training_summary(fold_results)
    plot_metrics(fold_results, VEGGIE_MODEL_RESULTS_DIR)

    print("\nTraining completed!")
    print(f"Models saved in: models/")
    print(f"Results saved in: results/")


if __name__ == '__main__':
    main()
