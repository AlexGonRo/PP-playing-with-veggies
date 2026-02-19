import torch

from src.utils import load_config, find_best_model
from src.training.evaluate_utils import BaseEvaluator
from src.custom_nn.veggie_cnn import VeggieCNN


class ModelEvaluator(BaseEvaluator):
    """Evaluator for custom VeggieCNN models."""

    def _load_model(self):
        """Load the trained VeggieCNN model."""
        
        model = VeggieCNN(num_classes=self.num_classes).to(self.device)
        model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        model.eval()
        print("VeggieCNN model loaded successfully!")
        return model


def main():
    # Configuration
    file_config = load_config()
    VEGGIE_MODEL_DIR = file_config.get('VEGGIE_MODEL_DIR')
    VEGGIE_MODEL_NAME = file_config.get('VEGGIE_MODEL_NAME')
    VEGGIE_MODEL_RESULTS_DIR = file_config.get('VEGGIE_MODEL_RESULTS_DIR')

    print("=" * 70)
    print("CNN MODEL EVALUATION")
    print("=" * 70)

    try:
        model_path = find_best_model(VEGGIE_MODEL_DIR, VEGGIE_MODEL_NAME)
        print(f"\nUsing model: {model_path}")
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("Please train a model first using train_cnn.py")
        exit(1)

    evaluator = ModelEvaluator(
        model_path=model_path,
        test_data_dir='resources/test'
    )

    evaluator.run_full_evaluation(batch_size=32, save_dir=VEGGIE_MODEL_RESULTS_DIR)


if __name__ == '__main__':
    main()
