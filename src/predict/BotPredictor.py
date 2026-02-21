import torch
from torchvision import datasets, transforms
from PIL import Image

from src.custom_nn import CustomEfficientNet
from src.custom_nn import VeggieCNN
from src.utils import find_best_model, load_config


class BotPredictor:
    """Base class for single-image inference."""

    def __init__(self, test_data_dir='resources/test', device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(f"Using device: {self.device}")

        self._transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Gather info about the classes
        # TODO So ugly and unnecesary. But it'll do for now
        self.test_data_dir = test_data_dir
        self.test_dataset = self._load_test_data()
        self.num_classes = len(self.test_dataset.classes)
        self.class_names = self.test_dataset.classes

        self.customEfficientNet, self.veggieCNN = self._load_models()
        # Default to EfficientNet if available, otherwise CNN
        if self.customEfficientNet:
            self.switch_to_efficientnet()
        elif self.veggieCNN:
            self.switch_to_cnn()
        else:
            raise RuntimeError("No trained models found. Train a model first.")


    def _load_test_data(self):
        """Load and preprocess test dataset."""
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


    def _load_models(self):
        """Load available models at startup."""
        # TODO Loads all models at the same time

        file_config = load_config()
        VEGGIE_MODEL_DIR = file_config.get('VEGGIE_MODEL_DIR')
        VEGGIE_MODEL_NAME = file_config.get('VEGGIE_MODEL_NAME')
        EFFICIENTNET_MODEL_DIR = file_config.get('EFFICIENTNET_MODEL_DIR')
        EFFICIENTNET_MODEL_NAME = file_config.get('EFFICIENTNET_MODEL_NAME')

        customEfficientNet = None
        try:
            model_path = find_best_model(EFFICIENTNET_MODEL_DIR, EFFICIENTNET_MODEL_NAME)
            customEfficientNet = CustomEfficientNet(num_classes=self.num_classes).to(self.device)
            customEfficientNet.load_state_dict(torch.load(model_path, map_location=self.device))
            customEfficientNet.eval()
            print(f"Loaded EfficientNet model: {model_path}")
        except FileNotFoundError:
            print("No fine-tuned EfficientNet model found")

        veggieCNN = None
        try:
            model_path = find_best_model(VEGGIE_MODEL_DIR, VEGGIE_MODEL_NAME)
            veggieCNN = VeggieCNN(num_classes=self.num_classes).to(self.device)
            veggieCNN.load_state_dict(torch.load(model_path, map_location=self.device))
            veggieCNN.eval()
            print(f"Loaded CNN model: {model_path}")
        except FileNotFoundError:
            print("No CNN model found")

        return customEfficientNet, veggieCNN

    def switch_to_cnn(self):
        """Switch to VeggieCNN model."""
        if self.veggieCNN is None:
            return -1
        self.active_predictor = self.veggieCNN
        self.active_model_name = "VeggieCNN"
        return 0

    def switch_to_efficientnet(self):
        """Switch to EfficientNet-B0 model."""
        if self.customEfficientNet is None:
            return -1
        self.active_predictor = self.customEfficientNet
        self.active_model_name =  "EfficientNet-B0"
        return 0

    def predict(self, image_path, top_k=5):
        """Run inference on a single image.

        Args:
            image_path: Path to the image file.
            top_k: Number of top predictions to return.

        Returns:
            dict with keys:
                'predicted_class': name of the top predicted class
                'confidence': confidence score of the top prediction (0-1)
                'top_predictions': list of {'class': str, 'confidence': float} dicts
        """
        img = Image.open(image_path).convert('RGB')
        tensor = self._transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.active_predictor(tensor)
            probs = torch.softmax(outputs, dim=1)[0]

        top_k = min(top_k, self.num_classes)
        top_probs, top_indices = probs.topk(top_k)

        top_predictions = [
            {'class': self.class_names[i.item()], 'confidence': p.item()}
            for p, i in zip(top_probs, top_indices)
        ]

        return {
            'predicted_class': top_predictions[0]['class'],
            'confidence': top_predictions[0]['confidence'],
            'top_predictions': top_predictions
        }
