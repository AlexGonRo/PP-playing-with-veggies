import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from PIL import Image
from tqdm import tqdm
import os
from train_cnn import VeggieCNN


class ModelEvaluator:
    """Class to evaluate trained CNN model on test dataset"""

    def __init__(self, model_path, test_data_dir='resources/test', device=None):
        """
        Initialize the evaluator

        Args:
            model_path: Path to saved model weights (.pth file)
            test_data_dir: Directory containing test images
            device: torch.device, if None will auto-detect
        """
        self.model_path = model_path
        self.test_data_dir = test_data_dir
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(f"Using device: {self.device}")
        print(f"Loading model from: {model_path}")
        print(f"Test data directory: {test_data_dir}")

        # Load test dataset to get number of classes
        self.test_dataset = self._load_test_data()
        self.num_classes = len(self.test_dataset.classes)
        self.class_names = self.test_dataset.classes

        # Initialize and load model
        self.model = self._load_model()

    def _load_test_data(self):
        """Load and preprocess test dataset"""
        test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

        test_dataset = datasets.ImageFolder(root=self.test_data_dir, transform=test_transform)
        print(f"\nTest dataset loaded!")
        print(f"Number of classes: {len(test_dataset.classes)}")
        print(f"Classes: {test_dataset.classes}")
        print(f"Total test images: {len(test_dataset)}")

        return test_dataset

    def _load_model(self):
        """Load the trained model"""
        model = VeggieCNN(num_classes=self.num_classes).to(self.device)
        model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        model.eval()
        print("Model loaded successfully!")
        return model

    def predict(self, image_path, top_k=3):
        """
        Predict the class of a single image

        Args:
            image_path: Path to the image file
            top_k: Number of top predictions to return

        Returns:
            Dictionary with predicted class, confidence, and top-k predictions
        """
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)

        probs, indices = torch.topk(probabilities, top_k, dim=1)
        probs = probs.squeeze().cpu().numpy()
        indices = indices.squeeze().cpu().numpy()

        top_predictions = [
            {'class': self.class_names[idx], 'confidence': float(prob)}
            for idx, prob in zip(indices, probs)
        ]

        predicted_class = top_predictions[0]['class']
        confidence = top_predictions[0]['confidence']

        print(f"\nPrediction for: {image_path}")
        print(f"  Predicted class: {predicted_class} ({confidence*100:.2f}%)")
        for i, pred in enumerate(top_predictions):
            print(f"  Top {i+1}: {pred['class']} ({pred['confidence']*100:.2f}%)")

        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'top_predictions': top_predictions
        }

    def evaluate(self, batch_size=32):
        """
        Evaluate model on test dataset

        Args:
            batch_size: Batch size for evaluation

        Returns:
            Dictionary containing evaluation metrics
        """
        test_loader = DataLoader(self.test_dataset, batch_size=batch_size,
                                shuffle=False, num_workers=0)

        all_predictions = []
        all_labels = []
        all_probs = []

        print("\nEvaluating model on test set...")

        with torch.no_grad():
            for inputs, labels in tqdm(test_loader, desc='Testing'):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(inputs)
                probabilities = torch.softmax(outputs, dim=1)
                _, predictions = outputs.max(1)

                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probabilities.cpu().numpy())

        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        conf_matrix = confusion_matrix(all_labels, all_predictions)

        results = {
            'accuracy': accuracy,
            'predictions': np.array(all_predictions),
            'labels': np.array(all_labels),
            'probabilities': np.array(all_probs),
            'confusion_matrix': conf_matrix
        }

        return results

    def print_results(self, results):
        """Print evaluation results"""
        print("\n" + "=" * 70)
        print("EVALUATION RESULTS")
        print("=" * 70)
        print(f"Overall Accuracy: {results['accuracy']*100:.2f}%")
        print("\nClassification Report:")
        print("-" * 70)
        report = classification_report(results['labels'], results['predictions'],
                                      target_names=self.class_names)
        print(report)

    def plot_confusion_matrix(self, results, save_path='results/confusion_matrix.png'):
        """
        Plot and save confusion matrix

        Args:
            results: Dictionary from evaluate() method
            save_path: Path to save the plot
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        plt.figure(figsize=(14, 12))
        sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names,
                   cbar_kws={'label': 'Count'})
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title(f'Confusion Matrix - Test Accuracy: {results["accuracy"]*100:.2f}%')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"\nConfusion matrix saved to: {save_path}")
        plt.close()

    def plot_per_class_accuracy(self, results, save_path='results/per_class_accuracy.png'):
        """
        Plot accuracy for each class

        Args:
            results: Dictionary from evaluate() method
            save_path: Path to save the plot
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # Calculate per-class accuracy
        conf_matrix = results['confusion_matrix']
        per_class_acc = conf_matrix.diagonal() / conf_matrix.sum(axis=1)

        # Create bar plot
        plt.figure(figsize=(12, 6))
        bars = plt.bar(range(len(self.class_names)), per_class_acc * 100)

        # Color bars based on accuracy
        for i, bar in enumerate(bars):
            if per_class_acc[i] >= 0.9:
                bar.set_color('green')
            elif per_class_acc[i] >= 0.7:
                bar.set_color('orange')
            else:
                bar.set_color('red')

        plt.xlabel('Class')
        plt.ylabel('Accuracy (%)')
        plt.title('Per-Class Accuracy on Test Set')
        plt.xticks(range(len(self.class_names)), self.class_names, rotation=45, ha='right')
        plt.ylim(0, 100)
        plt.axhline(y=results['accuracy']*100, color='b', linestyle='--',
                   label=f'Overall Acc: {results["accuracy"]*100:.2f}%')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Per-class accuracy plot saved to: {save_path}")
        plt.close()

    def show_sample_predictions(self, results, num_samples=15, save_path='results/sample_predictions.png'):
        """
        Show sample predictions with images

        Args:
            results: Dictionary from evaluate() method
            num_samples: Number of samples to display
            save_path: Path to save the plot
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # Get some correct and incorrect predictions
        correct_mask = results['predictions'] == results['labels']
        incorrect_mask = ~correct_mask

        correct_indices = np.where(correct_mask)[0]
        incorrect_indices = np.where(incorrect_mask)[0]

        # Select samples (mix of correct and incorrect)
        num_incorrect = min(5, len(incorrect_indices))
        num_correct = num_samples - num_incorrect

        selected_indices = []
        if len(incorrect_indices) > 0:
            selected_indices.extend(np.random.choice(incorrect_indices, size=num_incorrect, replace=False))
        if len(correct_indices) > 0:
            selected_indices.extend(np.random.choice(correct_indices, size=num_correct, replace=False))

        # Create plot
        fig, axes = plt.subplots(3, 5, figsize=(15, 9))
        axes = axes.flatten()

        # Inverse normalization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        for idx, sample_idx in enumerate(selected_indices[:num_samples]):
            img, label = self.test_dataset[sample_idx]
            pred = results['predictions'][sample_idx]
            prob = results['probabilities'][sample_idx][pred]

            # Denormalize image
            img_np = img.numpy().transpose(1, 2, 0)
            img_np = std * img_np + mean
            img_np = np.clip(img_np, 0, 1)

            # Plot
            axes[idx].imshow(img_np)
            axes[idx].axis('off')

            is_correct = label == pred
            color = 'green' if is_correct else 'red'
            title = f"True: {self.class_names[label]}\nPred: {self.class_names[pred]}\nConf: {prob:.2f}"
            axes[idx].set_title(title, fontsize=8, color=color)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Sample predictions saved to: {save_path}")
        plt.close()

    def run_full_evaluation(self, batch_size=32, save_dir='results'):
        """
        Run complete evaluation and generate all visualizations

        Args:
            batch_size: Batch size for evaluation
            save_dir: Directory to save results
        """
        # Evaluate
        results = self.evaluate(batch_size=batch_size)

        # Print results
        self.print_results(results)

        # Generate visualizations
        self.plot_confusion_matrix(results, save_path=f'{save_dir}/confusion_matrix.png')
        self.plot_per_class_accuracy(results, save_path=f'{save_dir}/per_class_accuracy.png')
        self.show_sample_predictions(results, save_path=f'{save_dir}/sample_predictions.png')

        print("\n" + "=" * 70)
        print("Evaluation complete!")
        print(f"All results saved to: {save_dir}/")
        print("=" * 70)

        return results


def find_best_model(models_dir='models'):
    """
    Find the best saved model (best_model_1.pth).

    Args:
        models_dir: Directory containing saved models

    Returns:
        Path to the best model
    """
    if not os.path.exists(models_dir):
        raise FileNotFoundError(f"Models directory '{models_dir}' not found!")

    best_path = os.path.join(models_dir, 'best_model_1.pth')
    if os.path.exists(best_path):
        return best_path

    # Fallback: return any .pth file found
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.pth')]
    if not model_files:
        raise FileNotFoundError(f"No .pth model files found in '{models_dir}'!")

    return os.path.join(models_dir, model_files[0])


def main():
    print("=" * 70)
    print("CNN MODEL EVALUATION")
    print("=" * 70)

    try:
        model_path = find_best_model('models')
        print(f"\nUsing model: {model_path}")
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("Please train a model first using train_cnn.py")
        exit(1)

    evaluator = ModelEvaluator(
        model_path=model_path,
        test_data_dir='resources/test'
    )

    evaluator.run_full_evaluation(batch_size=32, save_dir='results')


if __name__ == '__main__':
    main()
