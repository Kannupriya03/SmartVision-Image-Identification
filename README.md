# SmartVision — AI Image Identification System

SmartVision is a deep learning image classification project built on the **CIFAR-10** dataset (`10` classes, `50,000` training images, `10,000` test images). It compares a custom **Baseline CNN** trained from scratch against a transfer learning model built using **[MobileNetV2](https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2)** (`weights="imagenet"`, `include_top=False`), and includes an interactive **[Gradio](https://www.gradio.app/)** web interface for image predictions.

## Dataset Overview
- **Dataset:** CIFAR-10 (`32 × 32` RGB images across `10` categories: *Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck*)
- **Splits:** `50,000` training images and `10,000` test images (`45,000` train / `5,000` validation split used for the clean MobileNetV2 training run)

## Model Comparison (CIFAR-10 Test Set)

| Model | Approach | Test Accuracy | Test Loss |
| :--- | :--- | :---: | :---: |
| **Baseline CNN** | Custom CNN (`356,810` params) | `75.21%` (ref run: `74.06%`) | `0.7436` (ref run: `0.7701`) |
| **MobileNetV2** | Transfer Learning (`96 × 96` input, frozen base) | **85.07%** | **0.4416** |

- **Improvement:** MobileNetV2 improved CIFAR-10 test accuracy by **+9.86 percentage points** (`75.21%` to `85.07%`) over the baseline CNN.
- **Note:** Single-image confidence scores (such as `100%` on a clear test/app sample) reflect prediction certainty on one image and differ from overall `85.07%` test-set accuracy.

## Project Structure
- `notebooks/SmartVision_Image_Classification.ipynb` — End-to-end training, evaluation, comparison, and Gradio workflow in [Google Colab](https://colab.research.google.com/)
- `models/` — Saved `.keras` model files (`SmartVision_Baseline_CNN.keras`, `SmartVision_MobileNetV2_Final.keras`)
- `outputs/` — Training/evaluation graphs, confusion matrix, and app screenshots
- `documentation/` — Project report (`SmartVision_Final_Project_Report.docx`), architecture diagram, and accuracy chart
- `app/` — Application files (if running locally)
- `dataset/` — Placeholder folder (CIFAR-10 is loaded programmatically)