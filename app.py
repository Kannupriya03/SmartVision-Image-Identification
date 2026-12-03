from pathlib import Path
import gradio as gr
import numpy as np
from PIL import Image
import tensorflow as tf

CLASS_NAMES = [
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck",
]

# app/app.py se ../models/SmartVision_MobileNetV2_Final.keras ka path
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "SmartVision_MobileNetV2_Final.keras"
)

model = tf.keras.models.load_model(MODEL_PATH)


def predict_image(image):
  if image is None:
    return {}
  if isinstance(image, np.ndarray):
    pil_img = Image.fromarray(image.astype("uint8")).convert("RGB")
  else:
    pil_img = image.convert("RGB")

  resized = pil_img.resize((96, 96))
  img_array = np.asarray(resized, dtype="float32")
  batch = np.expand_dims(img_array, axis=0)

  predictions = model.predict(batch, verbose=0)[0]
  top_indices = np.argsort(predictions)[-3:][::-1]
  return {CLASS_NAMES[idx]: float(predictions[idx]) for idx in top_indices}


custom_css = """
.gradio-container {
    max-width: 1050px !important;
    margin: auto !important;
    padding-top: 18px !important;
}
#smartvision-header {
    text-align: center;
    padding: 16px 20px;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(255, 107, 0, 0.16), rgba(37, 99, 235, 0.14));
    border: 1px solid rgba(255, 255, 255, 0.12);
    margin-bottom: 14px;
}
#smartvision-header h1 {
    margin: 0 0 6px 0 !important;
    font-size: 1.85rem !important;
    font-weight: 700 !important;
}
#smartvision-header p {
    margin: 0 !important;
    font-size: 0.98rem !important;
    opacity: 0.9;
}
"""

theme = gr.themes.Soft(
    primary_hue="orange",
    secondary_hue="blue",
    neutral_hue="slate",
)

demo = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="numpy", label="Upload an Image", height=320),
    outputs=gr.Label(num_top_classes=3, label="SmartVision Predictions"),
    title="SmartVision - AI Image Identification System",
    description=(
        "<div id='smartvision-header'>"
        "<h1>SmartVision — AI Image Identification System</h1>"
        "<p>Upload an image to identify whether it belongs to one of the 10"
        " CIFAR-10 categories. Powered by <strong>MobileNetV2 Transfer"
        " Learning</strong> (85.07% CIFAR-10 test accuracy).</p>"
        "</div>"
    ),
    theme=theme,
    css=custom_css,
)

if __name__ == "__main__":
  demo.launch()