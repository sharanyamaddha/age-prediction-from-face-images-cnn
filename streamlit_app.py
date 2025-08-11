import streamlit as st
import cv2
import numpy as np
from PIL import Image
from keras.models import load_model
import tempfile
import os

# Set page config
st.set_page_config(
    page_title="Age Prediction App",
    page_icon="",
    layout="wide"
)

# Load the pre-trained age model
@st.cache_resource
def load_age_model():
    model_path = 'age_model_acc_0.825.h5'  # Update with your path
    return load_model(model_path)

age_model = load_age_model()

# Age ranges (must match your training labels)
AGE_RANGES = ['1-2', '3-9', '10-20', '21-27', '28-45', '46-65', '66-116']

# Load face cascade classifier
@st.cache_resource
def load_face_cascade():
    cascade_path = 'haarcascade_frontalface_default.xml'
    return cv2.CascadeClassifier(cascade_path)

face_cascade = load_face_cascade()

# Function to predict age
def predict_age(face_img):
    # Preprocess the face image to match model input requirements
    face_img = cv2.resize(face_img, (200, 200))
    face_img = face_img.reshape(-1, 200, 200, 1)  # Add batch and channel dimensions
    
    # Make prediction
    pred = age_model.predict(face_img)
    age_range = AGE_RANGES[np.argmax(pred)]
    confidence = np.max(pred) * 100
    
    return age_range, round(confidence, 2)

# Main app function
def main():
    st.title("Age Prediction from Faces")
    st.write("Upload an image containing faces to predict their age ranges")
    
    # File uploader
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Save uploaded file to temp file
        with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        
        # Read and display original image
        image = cv2.imread(tmp_path)
        original_image = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            st.success(f"Found {len(faces)} face(s) in the image")
            
            # Process each face
            predictions = []
            for i, (x, y, w, h) in enumerate(faces):
                # Extract face ROI
                face_roi = gray[y:y+h, x:x+w]
                
                # Predict age
                age_range, confidence = predict_age(face_roi)
                predictions.append((i+1, age_range))
                
                # Draw rectangle and label (without confidence)
                cv2.rectangle(image, (x, y), (x+w, y+h), (203, 12, 255), 2)
                label = f"{i+1}: {age_range}"
                cv2.putText(image, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Display results in columns
            col1, col2 = st.columns(2)
            
            with col1:
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), 
                        caption="Processed Image with Predictions", 
                        use_column_width=True)
            
            with col2:
                st.subheader("Prediction Results")
                for i, age_range in predictions:
                    st.markdown(f"""
                    **Face {i}**:
                    - Predicted Age Range: **{age_range}**
                    """)
                
                # Show original image in expander
                with st.expander("Show Original Image"):
                    st.image(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB), 
                            caption="Original Image", 
                            use_column_width=True)
        else:
            st.warning("No faces detected in the uploaded image.")
        
        # Clean up temp file
        os.unlink(tmp_path)

if __name__ == "__main__":
    main()