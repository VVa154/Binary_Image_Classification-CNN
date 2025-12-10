# Binary Image Classification using CNN & Transfer Learning

## Project Overview
This project demonstrates the implementation of Convolutional Neural Networks (CNN) and Transfer Learning models to classify images of two individuals: Di and Su. The project uses both a custom CNN and pre-trained models (VGG16, VGG19, InceptionV3) for image classification.

## Objective
- Build a CNN model from scratch to classify a small dataset of images.
- Implement transfer learning using pre-trained models for improved accuracy.
- Compare the performance of custom CNN and transfer learning models.

## Dataset
- Images of Di and Su were collected privately and used for training and testing.
- **Note:** The dataset is **not included** in this public repository to protect privacy.
- In your local environment, you can add your own images under `data/Di/` and `data/Su/`.
- Total images used in the original project: 226.

## Methodology
1. Image preprocessing: resizing, normalization, and label encoding.
2. Building a custom CNN model.
3. Transfer Learning using:
   - VGG16
   - VGG19
   - InceptionV3
4. Model training, evaluation, and confusion matrix generation.
5. Saving models and predictions for future reference.

## Technical Details
- Python 3.x, Keras, TensorFlow, OpenCV, NumPy, Matplotlib, Scikit-learn
- Models saved in `models/` folder:
  - `model.json`, `model.h5`, `model.hdf5`
- Predictions saved in `outputs/predictions.csv`
- Reference HTML file `CNN.html` contains example outputs for review.

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/CNN_TransferLearning_Project.git
   cd CNN_TransferLearning_Project

2. Install dependencies: pip install -r requirements.txt
3. Add your own images in the following structure: 
data/Di/
data/Su/
4. Run the main code: python cnn_transfer_learning.py
5. Check outputs/ for predictions and models/ for saved models.
6. The HTML file contains predictions and visualization of test images.  
 **Important:** The images are private. The HTML file is hosted securely restricted.https://drive.google.com/file/d/1OCHuJMdtFqv_z8VaEufhVgiqb3XAOUlR/view?usp=share_link and access is restricted.

