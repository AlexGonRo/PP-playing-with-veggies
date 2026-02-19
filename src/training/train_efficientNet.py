import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights

from src.utils import load_config
from src.training.BaseTrainer import BaseTrainer

class EfficientNetTrainer(BaseTrainer):
    def _create_model(self, num_classes):
        model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

        # Freeze all feature extraction layers
        for param in model.features.parameters():
            param.requires_grad = False
        # Replace classifier head (original: Dropout → Linear(1280, 1000))
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(1280, num_classes)
        )

        return model

    def _get_trainable_params(self, model):
        return model.classifier.parameters()


def main():
    file_config = load_config()
    trainer = EfficientNetTrainer(
        data_dir='resources/train',
        model_dir=file_config.get('EFFICIENTNET_MODEL_DIR'),
        model_name=file_config.get('EFFICIENTNET_MODEL_NAME'),
        results_dir=file_config.get('EFFICIENTNET_MODEL_RESULTS_DIR'),
        batch_size=32,
        num_epochs=20,
        learning_rate=0.0001,
        num_folds=5,
        early_stopping_patience=5,
        title='EFFICIENTNET-B0 FINE-TUNING'
    )
    trainer.train()


if __name__ == '__main__':
    main()
