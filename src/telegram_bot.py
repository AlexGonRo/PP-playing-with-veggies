import os
import tempfile
import logging

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

from src.predict import BotPredictor
from src.utils import load_config

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

botPredictor = None

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /start command."""
    global botPredictor

    models_available = []
    if botPredictor.customEfficientNet:
        models_available.append("EfficientNet-B0")
    if botPredictor.veggieCNN:
        models_available.append("VeggieCNN")

    await update.message.reply_text(
        f"Welcome! Send me a photo of a vegetable and I'll classify it.\n\n"
        f"Active model: {botPredictor.active_model_name}\n"
        f"Available models: {', '.join(models_available)}\n\n"
        f"Commands:\n"
        f"/cnn - Switch to VeggieCNN model\n"
        f"/efficientnet - Switch to EfficientNet-B0 model\n"
        f"/model - Show current model"
    )


async def switch_to_cnn(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Switch to VeggieCNN model."""
    global botPredictor

    switchResult = botPredictor.switch_to_cnn()
    if switchResult == -1:
        await update.message.reply_text("VeggieCNN model is not available.")
        return
    await update.message.reply_text("Switched to VeggieCNN model.")

async def switch_to_efficientnet(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Switch to EfficientNet-B0 model."""
    global botPredictor

    switchResult = botPredictor.switch_to_efficientnet()
    if  switchResult == -1:
        await update.message.reply_text("EfficientNet-B0 model is not available.")
        return
    await update.message.reply_text("Switched to EfficientNet-B0 model.")

async def show_model(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show current active model."""
    global botPredictor

    await update.message.reply_text(f"Current model: {botPredictor.active_model_name}")


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle incoming photo messages."""
    global botPredictor
    
    await update.message.reply_text("Classifying...")

    photo = update.message.photo[-1]
    file = await context.bot.get_file(photo.file_id)

    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
        tmp_path = tmp.name

    try:
        await file.download_to_drive(tmp_path)
        result = botPredictor.predict(tmp_path)

        lines = [f"<b>{result['predicted_class']}</b> ({result['confidence']*100:.1f}%)"]
        lines.append("")
        for i, pred in enumerate(result['top_predictions']):
            lines.append(f"{i+1}. {pred['class']} - {pred['confidence']*100:.1f}%")
        lines.append(f"\nModel: {botPredictor.active_model_name}")

        await update.message.reply_text("\n".join(lines), parse_mode='HTML') # parse_mode='HTML' because iff there are any special characters in the message, Telegram might freak out (it assumes it's markdown lannguage)
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        await update.message.reply_text(f"Failed to classify image: {e}")
    finally:
        os.unlink(tmp_path)


def main():
    global botPredictor

    config = load_config()
    token = config.get('TELEGRAM_BOT_TOKEN')
    if not token:
        print("Error: TELEGRAM_BOT_TOKEN not found in config.properties.")
        print("Copy config.properties.example to config.properties and add your token.")
        exit(1)
    test_data_dir='resources/test'  # TODO We need this to know how many classes we have/use. I rather remove it

    botPredictor = BotPredictor(test_data_dir)

    app = ApplicationBuilder().token(token).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("cnn", switch_to_cnn))
    app.add_handler(CommandHandler("efficientnet", switch_to_efficientnet))
    app.add_handler(CommandHandler("model", show_model))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))

    print(f"Bot started with {botPredictor.active_model_name} model. Polling...")
    app.run_polling()


if __name__ == '__main__':
    main()
