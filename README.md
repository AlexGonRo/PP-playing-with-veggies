# PP-playing-with-veggies

Vegetable Classification using Custom CNN with PyTorch

## Dataset

The dataset contains 18,000 images across 15 vegetable categories:
- Bean, Bitter_Gourd, Bottle_Gourd, Brinjal, Broccoli
- Cabbage, Capsicum, Carrot, Cauliflower, Cucumber
- Papaya, Potato, Pumpkin, Radish, Tomato

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure your data is organized as:
```
resources/
  └── train/
      ├── Bean/
      ├── Bitter_Gourd/
      ├── Bottle_Gourd/
      └── ... (other categories)
```

## Training

Run the training script:
```bash
python src/train_cnn.py
```

### Features
- **10-Fold Cross Validation**: Robust evaluation with 80/20 train/val split per fold
- **Custom CNN Architecture**: 4 convolutional blocks with batch normalization and dropout
- **Data Augmentation**: Random flips, rotations, and color jittering
- **Automatic Model Saving**: Best model from each fold saved to `models/`
- **Visualization**: Training curves plotted and saved to `results/`

### Configuration

Edit these variables in `src/train_cnn.py` to customize training:
- `BATCH_SIZE`: Default 32
- `NUM_EPOCHS`: Default 20
- `LEARNING_RATE`: Default 0.001
- `NUM_FOLDS`: Default 10

## Output

After training:
- Models saved in `models/best_model_fold{1-10}.pth`
- Training plots saved in `results/accuracy_plots.png`
- Console output shows accuracy and loss for each epoch and fold

## Evaluation

Evaluate your trained model on the test dataset:

```bash
python src/evaluate_model.py
```

### Evaluation Features

The `src.evaluate_model.ModelEvaluator` class provides:
- **Accuracy Metrics**: Overall accuracy and per-class performance
- **Confusion Matrix**: Visual heatmap showing prediction patterns
- **Per-Class Accuracy**: Bar chart highlighting strong/weak classes
- **Sample Predictions**: Visual grid showing correct/incorrect predictions
- **Classification Report**: Precision, recall, and F1-score for each class

### Evaluation Output

After evaluation:
- `results/confusion_matrix.png` - Confusion matrix heatmap
- `results/per_class_accuracy.png` - Bar chart of per-class accuracy
- `results/sample_predictions.png` - Sample predictions with images
- Console output with detailed classification report

### Using the Evaluator in Code

```python
from src.evaluate_model import ModelEvaluator

# Create evaluator
evaluator = ModelEvaluator(
    model_path='models/best_model_fold1.pth',
    test_data_dir='resources/test'
)

# Run evaluation
results = evaluator.run_full_evaluation(batch_size=32)

# Access results
print(f"Test Accuracy: {results['accuracy']*100:.2f}%")
```

## Single Image Prediction

Classify individual images using the `src/predict.py` script:

```bash
# Uses the first available model automatically
python src/predict.py <image_path>

# Specify a model explicitly
python src/predict.py <image_path> <model_path>
```

### Examples

```bash
python src/predict.py resources/test/Tomato/0001.jpg
python src/predict.py resources/test/Tomato/0001.jpg models/best_model_fold1.pth
```

The script outputs the predicted class with confidence and the top 3 predictions.