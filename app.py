from flask import Flask, render_template, request, send_from_directory, jsonify
from tensorflow.keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
from ultralytics import YOLO
import numpy as np
import os
import cv2
from PIL import Image
import uuid


# Initialize Flask app
app = Flask(__name__)


# Load the trained classification model
model = load_model('model/brain_tumor_detection_model.h5')

# Load the YOLO segmentation model
segmentation_model = YOLO('model/segment.pt')


# Class labels (in correct training order)
class_labels = ['glioma', 'meningioma', 'notumor', 'pituitary']


# Define the uploads folder
UPLOAD_FOLDER = './uploads'
SEGMENTED_FOLDER = './uploads/segmented'

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

if not os.path.exists(SEGMENTED_FOLDER):
    os.makedirs(SEGMENTED_FOLDER)


app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SEGMENTED_FOLDER'] = SEGMENTED_FOLDER


# Helper function to predict tumor type (Classification)
def predict_tumor(image_path):
    """
    Classify the tumor type using the trained CNN model.
    """
    IMAGE_SIZE = 128
    img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    img_array = img_to_array(img) / 255.0  # Normalize pixel values
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence_score = np.max(predictions, axis=1)[0]

    if class_labels[predicted_class_index] == 'notumor':
        return "No Tumor", confidence_score
    else:
        return f"Tumor: {class_labels[predicted_class_index]}", confidence_score


# Helper function to segment tumor using YOLO
def segment_tumor(image_path):
    """
    Segment the tumor region using the YOLO segmentation model.
    Returns the path to the segmented image and mask.
    """
    try:
        # Run YOLO segmentation with confidence threshold of 0.1
        results = segmentation_model.predict(image_path, conf=0.1, verbose=False)
        
        # Load original image
        original_image = cv2.imread(image_path)
        
        if original_image is None:
            return None, None
        
        # Generate unique filename for segmented output
        unique_id = str(uuid.uuid4())[:8]
        original_filename = os.path.splitext(os.path.basename(image_path))[0]
        segmented_filename = f"{original_filename}_segmented_{unique_id}.png"
        segmented_path = os.path.join(app.config['SEGMENTED_FOLDER'], segmented_filename)
        
        # Process results
        if results and len(results) > 0:
            result = results[0]
            
            # Create a copy for visualization
            annotated_image = original_image.copy()
            
            # Draw masks if available
            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()
                
                # Draw each mask with semi-transparent overlay
                for mask in masks:
                    # Resize mask to match image dimensions
                    mask_resized = cv2.resize(mask, (original_image.shape[1], original_image.shape[0]))
                    
                    # Create colored overlay (green for tumor region)
                    overlay = annotated_image.copy()
                    overlay[mask_resized > 0.5] = [0, 255, 0]  # Green color for segmented region
                    
                    # Blend overlay with original image
                    annotated_image = cv2.addWeighted(annotated_image, 0.7, overlay, 0.3, 0)
            
            # Draw bounding boxes if available
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                
                for box, conf in zip(boxes, confidences):
                    x1, y1, x2, y2 = map(int, box)
                    # Draw bounding box (red)
                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    # Put confidence score
                    cv2.putText(annotated_image, f'{conf:.2f}', (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # Save segmented image
            cv2.imwrite(segmented_path, annotated_image)
            
            return segmented_filename, True
        else:
            # No detections, return original image
            cv2.imwrite(segmented_path, original_image)
            return segmented_filename, False
            
    except Exception as e:
        print(f"Error during segmentation: {str(e)}")
        return None, None


# Route for the main page (index.html)
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Handle file upload
        file = request.files['file']
        if file:
            # Save the file
            file_location = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_location)

            # Predict the tumor (Classification)
            result, confidence = predict_tumor(file_location)

            # Segment the tumor (Segmentation)
            segmented_filename, has_detection = segment_tumor(file_location)

            # Return result along with image paths for display
            return render_template('index.html', 
                                 result=result, 
                                 confidence=f"{confidence*100:.2f}%", 
                                 file_path=f'/uploads/{file.filename}',
                                 segmented_path=f'/uploads/segmented/{segmented_filename}' if segmented_filename else None,
                                 has_detection=has_detection)

    return render_template('index.html', result=None)


# Route to serve uploaded files
@app.route('/uploads/<filename>')
def get_uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


# Route to serve segmented files
@app.route('/uploads/segmented/<filename>')
def get_segmented_file(filename):
    return send_from_directory(app.config['SEGMENTED_FOLDER'], filename)


if __name__ == '__main__':
    app.run(debug=True)
