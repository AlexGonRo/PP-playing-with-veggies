from src.utils import load_config
from src.training.BaseTrainer import BaseTrainer
from src.custom_nn.CustomEfficientNet import CustomEfficientNet


class EfficientNetTrainer(BaseTrainer):
    def _create_model(self, num_classes):
        return CustomEfficientNet(num_classes)

    def _get_trainable_params(self, model):
        return model.model.classifier.parameters()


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
