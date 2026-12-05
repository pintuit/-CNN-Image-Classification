# CNN Image Classification

A small image-classification project made with Python, TensorFlow and Streamlit. It trains a Convolutional Neural Network on CIFAR-10 and lets a user upload an image to get a prediction.

## Dataset

The project uses CIFAR-10. TensorFlow downloads it automatically the first time the data loader runs. It has 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck.

## What is included

- CNN with three convolutional blocks
- Random flip, rotation and zoom for data augmentation
- Batch normalization and dropout
- Early stopping based on validation loss
- Best-model checkpoint
- Accuracy and loss graphs
- Classification report with precision, recall and F1-score
- Confusion matrix
- Streamlit image upload page

## Setup

Python 3.10 or 3.11 is recommended.

```bash
# Create and activate a virtual environment (optional but recommended)
python -m venv .venv

# Windows
.venv\\Scripts\\activate

# Install packages
pip install -r requirements.txt
```

## Run the project

Run these commands from the main project folder:

```bash
python -m src.train
python -m src.evaluate
streamlit run app.py
```

The first training run downloads CIFAR-10 and can take some time. Training is set to a maximum of 20 epochs. Early stopping can finish it earlier if validation loss stops improving.

Open the local Streamlit address shown in the terminal, usually `http://localhost:8501`.

## Output files

- `models/cnn_model.keras`: trained model
- `outputs/accuracy.png`: training and validation accuracy
- `outputs/loss.png`: training and validation loss
- `outputs/classification_report.txt`: precision, recall, F1-score and accuracy
- `outputs/confusion_matrix.png`: confusion matrix

## Notes

CIFAR-10 images are only 32 by 32 pixels. The model is intended for learning and demonstration, not for professional or safety-critical use. An uploaded photo may be classified poorly if it is very different from the small CIFAR-10 images. The model is trained locally on your computer, so training time depends on your CPU/GPU.

## Project structure

```text
CNN-Image-Classification/
├── src/
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── models/
├── outputs/
├── app.py
├── requirements.txt
└── README.md
```
