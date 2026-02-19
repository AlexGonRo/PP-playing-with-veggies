import os

def load_config(path='config.properties'):
    """Load key=value pairs from a properties file."""
    config = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    config[key.strip()] = value.strip()
    return config


def find_best_model(models_dir='models', model_name='best_model'):
    """Find the best saved model by prefix.

    Args:
        models_dir: Directory containing saved models
        model_name: Model name

    Returns:
        Path to the best model
    """
    if not os.path.exists(models_dir):
        raise FileNotFoundError(f"Models directory '{models_dir}' not found!")

    best_path = os.path.join(models_dir, model_name)
    if os.path.exists(best_path):
        return best_path
    else:
        raise FileNotFoundError(f"No model files with name '{model_name}' found in '{models_dir}'!")
