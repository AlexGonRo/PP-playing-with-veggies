import torch

from src.utils import load_config, find_best_model
from src.training.evaluate_utils import BaseEvaluator
from src.training.train_efficientNet import create_efficientnet


class FinetuneEvaluator(BaseEvaluator):
    """Evaluator for fine-tuned EfficientNet-B0 models."""

    def _load_model(self):
        """Load the fine-tuned EfficientNet-B0 model."""
        
        model = create_efficientnet(self.num_classes).to(self.device)
        model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        model.eval()
        print("Fine-tuned EfficientNet-B0 model loaded successfully!")
        return model


def main():
    # Configuration
    file_config = load_config()
    EFFICIENTNET_MODEL_DIR = file_config.get('EFFICIENTNET_MODEL_DIR')
    EFFICIENTNET_MODEL_NAME = file_config.get('EFFICIENTNET_MODEL_NAME')
    EFFICIENTNET_MODEL_RESULTS_DIR = file_config.get('EFFICIENTNET_MODEL_RESULTS_DIR')

    print("=" * 70)
    print("EFFICIENTNET-B0 FINE-TUNED MODEL EVALUATION")
    print("=" * 70)

    try:
        model_path = find_best_model(EFFICIENTNET_MODEL_DIR, EFFICIENTNET_MODEL_NAME)
        print(f"\nUsing model: {model_path}")
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("Please fine-tune a model first using train_efficientNet.py")
        exit(1)

    evaluator = FinetuneEvaluator(
        model_path=model_path,
        test_data_dir='resources/test'
    )

    evaluator.run_full_evaluation(batch_size=32, save_dir=EFFICIENTNET_MODEL_RESULTS_DIR)


if __name__ == '__main__':
    main()
