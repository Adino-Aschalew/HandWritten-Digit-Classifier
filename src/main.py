import tensorflow as tf
from tensorflow.keras.datasets import mnist
from matplotlib import pyplot as plt

from utils import preprocess_data, build_model, evaluate_model, make_predictions, predict_from_image
from visualization import visualize_predictions, plot_predictions_distribution

# Import TensorFlow
tf.get_logger().setLevel('ERROR')
print('Using TensorFlow version', tf.__version__)

# Load the MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()
print('x_train shape: ', x_train.shape)
print('y_train shape: ', y_train.shape)
print('x_test shape: ', x_test.shape)
print('y_test shape: ', y_test.shape)

# Preprocess the data
x_train_norm, x_test_norm, y_train_encoded, y_test_encoded, x_mean, x_std = preprocess_data(
    x_train, x_test, y_train, y_test
)

# Create the model
model = build_model()

# Train the model
model.fit(x_train_norm, y_train_encoded, epochs=100)

# Evaluate the model
loss, accuracy = evaluate_model(model, x_test_norm, y_test_encoded)
print('Test set accuracy: ', accuracy * 100)

# Make predictions on the test set
preds = make_predictions(model, x_test_norm)
print("Shape of preds: ", preds.shape)

# Visualize predictions on sample images
visualize_predictions(preds, x_test, y_test, start_index=0, num_images=100)

# Plot probability distribution of a specific prediction
index = 8  # Choose an index to visualize
plot_predictions_distribution(preds, index)

# Test on custom PNG image (uncomment and update path to use)
image_path = 'C:/Users/DataBase/Handwritten Digit Classifier/assets/0.png'
predicted_digit, confidence, prob_dist, processed_img = predict_from_image(
    model, image_path, x_mean, x_std
)
print(f'Predicted digit: {predicted_digit}')
print(f'Confidence: {confidence:.2f}%')
print(f'All probabilities: {prob_dist}')

# Display the image and prediction
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.imshow(processed_img, cmap='gray')
plt.title('Processed Image (28x28)')
plt.axis('off')
plt.subplot(1, 3, 2)
plt.bar(range(10), prob_dist, color='blue')
plt.xlabel('Digit')
plt.ylabel('Probability')
plt.title(f'Prediction: {predicted_digit} ({confidence:.1f}%)')
plt.subplot(1, 3, 3)
plt.bar(range(10), prob_dist, color='blue')
plt.xlabel('Digit')
plt.ylabel('Probability')
plt.title('Zoomed View')
plt.ylim(0, max(prob_dist) * 1.1)
plt.show()