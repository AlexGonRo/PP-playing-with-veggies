import torch

from src.custom_nn.veggie_cnn import VeggieCNN
from src.utils import load_config
from src.training.BaseTrainer import BaseTrainer


class VeggieTrainer(BaseTrainer):
    def _create_model(self, num_classes):
        return VeggieCNN(num_classes=num_classes)


def main():
    file_config = load_config()
    trainer = VeggieTrainer(
        data_dir='resources/train',
        model_dir=file_config.get('VEGGIE_MODEL_DIR'),
        model_name=file_config.get('VEGGIE_MODEL_NAME'),
        results_dir=file_config.get('VEGGIE_MODEL_RESULTS_DIR'),
        batch_size=32,
        num_epochs=20,
        learning_rate=0.001,
        num_folds=5,
        early_stopping_patience=5,
        title='VEGGIE CNN TRAINING'
    )
    trainer.train()


if __name__ == '__main__':
    main()
