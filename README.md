# PP-playing-with-veggies

Vegetable image classifier using PyTorch with two model architectures and a Telegram bot for inference.

## Dataset

Uses the [Vegetable Image Dataset](https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset/data) from Kaggle. It contains 18,000 images across 15 vegetable categories.

> M. I. Ahmed, S. M. Mamun, and A. U. Z. Asif, "DCNN-Based Vegetable Image Classification Using Transfer Learning: A Comparative Study," *2021 5th International Conference on Computer, Communication and Signal Processing (ICCCSP)*, 2021, pp. 235-243, doi: [10.1109/ICCCSP52374.2021.9465499](https://doi.org/10.1109/ICCCSP52374.2021.9465499)

Images are organized in ImageFolder format:
```
resources/
  ├── train/
  │   ├── Bean/
  │   ├── Bitter_Gourd/
  │   └── ... (other categories)
  └── test/
      ├── Bean/
      ├── Bitter_Gourd/
      └── ... (other categories)
```

## Setup

1. Create a virtual environment and install dependencies:
```bash
python -m venv .venv
.venv/Scripts/activate
pip install -r requirements.txt  # Check your Cuda version before installing
```

2. Copy `config.properties.example` to `config.properties` and specify your working environment. At the very least, you´ll need to add your `TELEGRAM_BOT_TOKEN`.

## Training

All scripts must be run with `python -m` from the project root:

```bash
python -m src.training.train_cnn           # Train VeggieCNN (custom CNN architecture)
python -m src.training.train_efficientNet  # Fine-tune EfficientNet-B0
```

### Output

After training:
- Best model saved to the path configured in `config.properties`.
- Training accuracy plots saved to the configured results directory.
- Console output shows accuracy and loss for each epoch and fold.

## Evaluation

Evaluate trained models on the test dataset:

```bash
python -m src.training.evaluate_cnn           # Evaluate VeggieCNN
python -m src.training.evaluate_efficientNet  # Evaluate EfficientNet-B0
```

Generates:
- Confusion matrix heatmap
- Per-class accuracy bar chart
- Sample predictions grid with correct/incorrect highlights
- Classification report with precision, recall, and F1-score

## Telegram Bot

A Telegram bot for live image classification:

```bash
python -m src.telegram_bot
```

Requires `TELEGRAM_BOT_TOKEN` in `config.properties`.

### Commands
- `/start` — Welcome message with available models
- `/cnn` — Switch to VeggieCNN
- `/efficientnet` — Switch to EfficientNet-B0
- `/model` — Show current active model

Send a photo to get top-5 predictions with confidence scores.
