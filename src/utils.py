import numpy as np
from PIL import Image
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

def preprocess_data(x_train, x_test, y_train, y_test):
    # Normalize the pixel values to be between 0 and 1
    x_test_reshaped = x_test.reshape(x_test.shape[0], -1)
    x_train_reshaped = x_train.reshape(x_train.shape[0], -1)
    x_train_reshaped = x_train_reshaped / 255.0
    x_test_reshaped = x_test_reshaped / 255.0
    x_mean = np.mean(x_train_reshaped, axis=0)
    x_std = np.std(x_train_reshaped, axis=0)
    
    epsilon = 1e-10
    
    x_train_norm = (x_train_reshaped - x_mean) / (x_std + epsilon)
    x_test_norm = (x_test_reshaped - x_mean) / (x_std + epsilon)

    # Convert labels to categorical one-hot encoding

    y_train_categorical = to_categorical(y_train, 10)
    y_test_categorical = to_categorical(y_test, 10)
    
    # Return the preprocessed data + mean/std for custom image prediction
    return x_train_norm, x_test_norm, y_train_categorical, y_test_categorical, x_mean, x_std

def build_model():
        # Build the model
        model = Sequential([
        Dense(128, activation='relu', input_shape=(784,)),
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])
        model.compile(
        optimizer='sgd',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
        return model

def evaluate_model(model, x_test_norm, y_test_encoded):
        
    loss, accuracy = model.evaluate(x_test_norm, y_test_encoded)  
    return loss, accuracy

def make_predictions(model, x_test_norm):
    
    predcs = model.predict(x_test_norm)
    return predcs

def predict_from_image(model, image_path, x_mean, x_std, epsilon=1e-10):
    # Load the PNG image
    img = Image.open(image_path).convert('L')  # Convert to grayscale
    
    # Resize to 28x28 (MNIST size)
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    
    # Convert to numpy array
    img_array = np.array(img)
    
    # Invert colors if needed (MNIST: white digit on black, PNGs: usually black on white)
    # If mean is high (>127), it's likely black background (MNIST style)
    # If mean is low (<127), it's likely white background (need to invert)
    if np.mean(img_array) > 127:
        img_array = 255 - img_array
    
    # Flatten and normalize
    img_flat = img_array.reshape(1, -1) / 255.0
    
    # Apply same standardization as training data
    img_norm = (img_flat - x_mean) / (x_std + epsilon)
    
    # Make prediction
    prediction = model.predict(img_norm, verbose=0)
    predicted_digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    
    return predicted_digit, confidence, prediction[0], img_array