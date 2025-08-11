# Age Prediction from Face Images using CNN

This project predicts human age groups from facial images using a custom-trained Convolutional Neural Network (CNN).  
It detects multiple faces in an image, preprocesses them, and classifies them into one of seven predefined age ranges.

## 🚀 Features
- **Multi-face detection** using OpenCV Haar Cascade.
- **CNN-based classification** into 7 age groups:  
  `1–2`, `3–9`, `10–20`, `21–27`, `28–45`, `46–65`, `66–116`.
- **Streamlit-based GUI** for interactive usage.
- **Grayscale image processing** for efficiency.
- Achieved **83% accuracy** on the test dataset.

## 🛠️ Tech Stack
- **Programming Language**: Python 3.9
- **Deep Learning Framework**: TensorFlow / Keras
- **Libraries**: NumPy, Pandas, Matplotlib, Seaborn, OpenCV, Scikit-learn, Streamlit
- **Development Environment**: Google Colab

## 📊 Results
- **Test Accuracy**: 83.10%
- **Model**: Custom CNN with Adam optimizer and dropout regularization.
- **Visualization**: Bounding boxes with predicted age range and confidence score.

## Example Output (GUI):

![Upload Page](gui.jpg)

### Prediction Results

![Prediction Results](sample_image.jpg)

