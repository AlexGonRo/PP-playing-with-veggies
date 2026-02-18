import sys
from evaluate_model import ModelEvaluator, find_best_model


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path> [model_path]")
        print("Example: python predict.py resources/test/Tomato/0001.jpg")
        print("Example: python predict.py resources/test/Tomato/0001.jpg models/best_model_fold1.pth")
        sys.exit(1)

    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else find_best_model('models')

    evaluator = ModelEvaluator(
        model_path=model_path,
        test_data_dir='resources/test'
    )

    evaluator.predict(image_path)


if __name__ == '__main__':
    main()
