# Handwritten Digit Classifier

This project is a neural network that recognizes handwritten digits (0-9) using the MNIST dataset and TensorFlow.

## What is MNIST?

MNIST is a famous dataset of 70,000 grayscale images of handwritten digits (0-9). Each image is 28×28 pixels. It's like the "Hello World" of machine learning - everyone uses it to learn.

- **60,000 images** for training
- **10,000 images** for testing
- Each image is labeled with the correct digit

## How to Run

```bash
cd c:\Users\DataBase\Handwritten Digit Classifier\src
tf-env\Scripts\activate
python main.py
```

---

## Features

This project includes the following features:

### 1. Automatic Data Loading & Preprocessing
- **Downloads MNIST automatically** on first run (no manual download needed)
- **Normalizes pixel values** from 0-255 to 0.0-1.0 range
- **Standardizes data** using mean and standard deviation for better training
- **One-hot encodes labels** for multi-class classification

### 2. Configurable Neural Network Training
- **Adjustable epochs**: Change `epochs=3` to train longer for better accuracy
- **Batch processing**: Uses batches of 32 images for efficient training
- **Progress tracking**: Shows real-time accuracy and loss during training
- **Fast convergence**: Achieves ~95% accuracy in just 3 epochs

### 3. Model Evaluation & Metrics
- **Test accuracy calculation**: Measures performance on unseen test data
- **Loss tracking**: Monitors how well the model is learning
- **Prediction shape inspection**: Verifies output dimensions (10,000 × 10)

### 4. Visualization Tools
- **10×10 prediction grid**: Displays 100 test images with predictions
  - Blue labels = correct predictions
  - Red labels = wrong predictions
  - Shows index, prediction, and ground truth for each image
- **Probability distribution plot**: Bar chart showing confidence for each digit class
  - Helps understand model uncertainty
  - Useful for debugging wrong predictions

### 5. Adjustable Parameters
- **`start_index`**: Choose which test image to start visualizing from
- **`num_images`**: Display any number of images (default: 100 in 10×10 grid)
- **`index`**: Select specific image for probability distribution analysis

### 6. Custom Image Prediction (PNG Support)
- **Load any PNG image** and test it on your trained model
- **Automatic preprocessing**: Resizes to 28×28, converts to grayscale, applies same normalization
- **Auto-inverts colors** based on image brightness (handles black-on-white or white-on-black)
- **Returns prediction + confidence** + full probability distribution

### 7. Clean Console Output
- **TensorFlow warnings suppressed** for cleaner output
- **Dataset shapes printed** for verification
- **Training progress bars** showing epochs and batches
- **Final accuracy percentage** clearly displayed

---

## Testing Your Own Images

After training, you can test the model on your own handwritten digit images:

```python
# In main.py, uncomment this section at the bottom:
image_path = 'path/to/your/digit.png'
predicted_digit, confidence, prob_dist, processed_img = predict_from_image(
    model, image_path, x_mean, x_std
)
print(f'Predicted digit: {predicted_digit}')
print(f'Confidence: {confidence:.2f}%')
```

**Requirements for the PNG**:
- Any size (automatically resized to 28×28)
- Grayscale or color (automatically converted)
- Black digit on white background (or vice versa - auto-detected)
- Single digit per image

**Example workflow**:
1. Draw a digit in Paint/Photoshop
2. Save as `my_digit.png`
3. Update `image_path = 'my_digit.png'` in main.py
4. Run `python main.py`
5. See prediction and confidence bar chart

---

## File Structure

```
Handwritten Digit Classifier/
├── src/
│   ├── main.py              # Entry point - runs the whole pipeline
│   ├── utils.py             # Helper functions for data & model
│   └── visualization.py     # Functions to display results
└── README.md                # This file
```

---

## main.py - The Main Script

This is where everything starts. It orchestrates the entire machine learning workflow.

### Line-by-Line Explanation:

```python
import tensorflow as tf
```
**TensorFlow** - Google's machine learning library. It provides tools to build and train neural networks.

```python
from tensorflow.keras.datasets import mnist
```
**Keras** is a user-friendly API that sits on top of TensorFlow. This imports the MNIST dataset loader.

```python
from matplotlib import pyplot as plt
```
**Matplotlib** is a plotting library. `pyplot` is the module for creating graphs and images.

```python
from utils import preprocess_data, build_model, evaluate_model, make_predictions
from visualization import visualize_predictions, plot_predictions_distribution
```
Imports our custom helper functions from the other files.

```python
tf.get_logger().setLevel('ERROR')
```
Hides TensorFlow warning messages so output is cleaner.

```python
print('Using TensorFlow version', tf.__version__)
```
Shows which version of TensorFlow is installed.

```python
(x_train, y_train), (x_test, y_test) = mnist.load_data()
```
Downloads and loads the MNIST dataset:
- **x_train**: 60,000 training images (28×28 pixels each)
- **y_train**: 60,000 labels (the correct digits, 0-9)
- **x_test**: 10,000 test images
- **y_test**: 10,000 test labels

```python
print('x_train shape: ', x_train.shape)
```
Shows the dimensions. Output: `(60000, 28, 28)` means 60,000 images, each 28×28 pixels.

```python
x_train_norm, x_test_norm, y_train_encoded, y_test_encoded = preprocess_data(
    x_train, x_test, y_train, y_test
)
```
Calls the preprocessing function to prepare the data for training.

```python
model = build_model()
```
Creates the neural network architecture.

```python
model.fit(x_train_norm, y_train_encoded, epochs=3)
```
**Trains the model**:
- Shows the data 3 times (3 epochs)
- Learns patterns between pixels and digits
- Output shows progress: `1875/1875` batches processed, `accuracy` and `loss` values

```python
loss, accuracy = evaluate_model(model, x_test_norm, y_test_encoded)
print('Test set accuracy: ', accuracy * 100)
```
Tests the trained model on unseen data. Expected output: **~95% accuracy**.

```python
preds = make_predictions(model, x_test_norm)
print("Shape of preds: ", preds.shape)
```
Gets predictions for all 10,000 test images. Output: `(10000, 10)` - 10,000 predictions, each with 10 probability scores (one per digit 0-9).

```python
visualize_predictions(preds, x_test, y_test, start_index=0, num_images=100)
```
Displays a 10×10 grid of test images with predictions. Red = wrong, Blue = correct.

```python
plot_predictions_distribution(preds, index=8)
```
Shows a bar chart of probabilities for image #8 (which digits the model thinks it is).

---

## utils.py - Helper Functions

Contains reusable functions for data processing and model building.

### preprocess_data()

```python
import numpy as np
from tensorflow.keras.utils import to_categorical
```
- **numpy (np)**: Library for numerical operations on arrays
- **to_categorical**: Converts labels like "5" to one-hot vectors like `[0,0,0,0,0,1,0,0,0,0]`

```python
x_test_reshaped = x_test.reshape(x_test.shape[0], -1)
```
Flattens 28×28 images into 784-length vectors. `-1` means "calculate this dimension automatically".

```python
x_train_reshaped = x_train_reshaped / 255.0
```
**Normalization**: Pixel values are 0-255. Dividing by 255 makes them 0.0-1.0. This helps the model train better.

```python
x_mean = np.mean(x_train_reshaped, axis=0)
x_std = np.std(x_train_reshaped, axis=0)
```
- **mean**: Average value of each pixel across all training images
- **std (standard deviation)**: How much each pixel varies

```python
x_train_norm = (x_train_reshaped - x_mean) / (x_std + epsilon)
```
**Standardization**: Centers data around 0 with unit variance. Makes training faster and more stable.
- **epsilon**: Tiny number (1e-10) to prevent division by zero

```python
y_train_categorical = to_categorical(y_train, 10)
```
**One-hot encoding**: Converts single numbers (0-9) into 10-element arrays where only the correct digit is 1, others are 0.

**Example**: Label `3` becomes `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`

### build_model()

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
```
- **Sequential**: A linear stack of layers (data flows one direction)
- **Dense**: Fully connected layer (every neuron connects to every neuron in next layer)
- **Flatten**: Converts 2D to 1D (not used here since we already flattened)

```python
model = Sequential([
    Dense(128, activation='relu', input_shape=(784,)),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])
```
**Neural Network Architecture**:

1. **First Dense Layer**: 128 neurons, ReLU activation
   - **128**: Number of neurons (learns 128 different patterns)
   - **ReLU** (Rectified Linear Unit): `f(x) = max(0, x)` - outputs 0 for negative, x for positive
   - **input_shape=(784,)**: Each input is a 784-pixel flattened image

2. **Second Dense Layer**: 128 neurons, ReLU activation
   - Learns higher-level combinations of patterns

3. **Third Dense Layer**: 10 neurons, Softmax activation
   - **10**: One per digit (0-9)
   - **Softmax**: Converts outputs to probabilities that sum to 1.0

```python
model.compile(
    optimizer='sgd',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```
- **optimizer='sgd'**: Stochastic Gradient Descent - how the model updates weights to minimize error
- **loss='categorical_crossentropy'**: Measures how wrong the predictions are (for multi-class classification)
- **metrics=['accuracy']**: What we want to track (% of correct predictions)

### evaluate_model()

```python
loss, accuracy = model.evaluate(x_test_norm, y_test_encoded)
```
Runs the test data through the model and returns the loss and accuracy values.

### make_predictions()

```python
predcs = model.predict(x_test_norm)
```
Returns probability distributions for each test image (10 probabilities per image).

---

## visualization.py - Display Functions

Creates visual displays of predictions.

### visualize_predictions()

**Parameters Explained**:
- **predcs**: Prediction probabilities (10,000 × 10 array)
- **x_test**: Original test images (for display)
- **y_test**: Ground truth labels
- **num_images**: How many to show (default 100 in a 10×10 grid)
- **start_index**: Which test image to start from

```python
plt.figure(figsize=(15,15))
```
Creates a 15×15 inch figure (large enough for 100 images).

```python
plt.subplot(10, 10, i + 1)
```
Creates a 10×10 grid of subplots. Each cell shows one image.

```python
plt.xticks([])
plt.yticks([])
plt.grid(False)
```
Hides axis ticks and grid lines for cleaner display.

```python
pred = np.argmax(predcs[start_index + i])
```
**argmax**: Returns the index of the highest probability. Since indices 0-9 correspond to digits 0-9, this gives the predicted digit.

```python
gt = y_test[start_index + i]
```
**gt = Ground Truth**: The actual correct label from the dataset.

```python
col = 'blue' if pred == gt else 'red'
```
Sets color: Blue for correct predictions, Red for mistakes.

```python
plt.imshow(x_test[start_index + i], cmap=plt.cm.binary)
```
Displays the image. `cmap=plt.cm.binary` uses black-and-white colormap.

```python
plt.xlabel('i={}, pred={}, gt={}'.format(start_index + i, pred, gt), color=col, fontsize=8)
```
Shows index, prediction, and ground truth below each image.

```python
plt.title(f"Pred: {pred}", color=col, fontsize=9)
```
Shows the predicted digit as the title.

```python
plt.tight_layout()
```
Automatically adjusts spacing between subplots so labels don't overlap.

```python
plt.show()
```
Opens a window displaying the figure.

### plot_predictions_distribution()

```python
plt.bar(range(10), predcs[index], color='blue')
```
Creates a bar chart with bars for digits 0-9, heights = confidence scores.

```python
plt.plot(predcs[index], marker='o', color='red')
```
Adds a red line with circles showing the same probabilities (for clarity).

---

## Abbreviations & Terms Explained

| Abbreviation | Meaning | Explanation |
|--------------|---------|-------------|
| **gt** | Ground Truth | The actual correct answer/label from the dataset |
| **pred** | Prediction | What the model thinks the answer is |
| **predcs** | Predictions | Probability scores for each class (variable name) |
| **sgd** | Stochastic Gradient Descent | Algorithm that adjusts model weights to minimize error |
| **ReLU** | Rectified Linear Unit | Activation function: `max(0, x)` |
| **softmax** | Softmax | Converts scores to probabilities that sum to 1 |
| **loss** | Loss | How wrong the model is (lower = better) |
| **accuracy** | Accuracy | % of correct predictions (higher = better) |
| **epochs** | Epochs | Number of times the model sees the entire training data |
| **batch** | Batch | A group of samples processed together (default 32) |
| **one-hot** | One-hot encoding | Converting a label to an array with a single "1" |
| **epsilon** | Epsilon | Very small number (1e-10) to prevent division by zero |
| **std** | Standard Deviation | Measure of how spread out values are |
| **norm** | Normalization/Standardization | Scaling data to a standard range |

---

## Expected Output

When you run `python main.py`, you should see:

```
Using TensorFlow version 2.21.0
x_train shape:  (60000, 28, 28)
y_train shape:  (60000,)
x_test shape:  (10000, 28, 28)
y_test shape:  (10000,)
Epoch 1/3
1875/1875 [==============================] - 7s 2ms/step - accuracy: 0.8719 - loss: 0.4514
Epoch 2/3
1875/1875 [==============================] - 3s 1ms/step - accuracy: 0.9430 - loss: 0.1947
Epoch 3/3
1875/1875 [==============================] - 3s 1ms/step - accuracy: 0.9574 - loss: 0.1466
313/313 [==============================] - 1s 1ms/step - accuracy: 0.9528 - loss: 2839.9067
Test set accuracy:  95.28
313/313 [==============================] - 0s 978us/step
Shape of preds:  (10000, 10)
```

Then two windows will open:
1. **10×10 Grid**: Shows 100 handwritten digits with predictions
2. **Bar Chart**: Shows probability distribution for image #8

### What Each Output Means:

- **x_train shape (60000, 28, 28)**: 60,000 training images, each 28×28 pixels
- **1875/1875**: Number of batches (60,000 ÷ 32 ≈ 1875)
- **accuracy: 0.8719**: 87% of training examples correct (epoch 1)
- **loss: 0.4514**: Error magnitude (decreases as model learns)
- **Test accuracy ~95%**: Model correctly identifies ~95 out of 100 new digits
- **Shape of preds (10000, 10)**: 10,000 predictions, each with 10 probability scores

---

## Algorithms Used

### 1. Neural Network Architecture: Feedforward Neural Network (FNN)

We use a **Multi-Layer Perceptron (MLP)**, also called a **Feedforward Neural Network**. This is the simplest type of neural network where data flows in one direction (forward) from input to output.

**Architecture Details**:
- **Input Layer**: 784 neurons (28×28 pixels flattened)
- **Hidden Layer 1**: 128 neurons with ReLU activation
- **Hidden Layer 2**: 128 neurons with ReLU activation
- **Output Layer**: 10 neurons with Softmax activation (one per digit 0-9)

**Total Parameters**: ~100,000 (weights + biases)

### 2. Optimization Algorithm: Stochastic Gradient Descent (SGD)

**SGD** is the algorithm that teaches the network how to improve.

**How it works**:
1. **Forward Pass**: Data goes through the network, produces a prediction
2. **Calculate Loss**: Measure how wrong the prediction is using Cross-Entropy Loss
3. **Backward Pass (Backpropagation)**: Calculate how each weight contributed to the error
4. **Update Weights**: Adjust weights slightly to reduce error
5. **Repeat** for all training data

**Why "Stochastic"?**: Instead of using all 60,000 images at once (slow), we use small random batches of 32 images. This is faster and helps escape local minima.

### 3. Activation Functions

**ReLU (Rectified Linear Unit)**:
```
f(x) = max(0, x)
```
- If input is negative → output 0
- If input is positive → output the input
- **Why?**: Simple, fast, prevents vanishing gradient problem

**Softmax**:
```
f(xᵢ) = e^(xᵢ) / Σ e^(xⱼ)
```
- Converts raw scores to probabilities (0-1) that sum to 1
- **Why?**: Gives us a confidence distribution over 10 possible digits

### 4. Loss Function: Categorical Cross-Entropy

Measures the difference between predicted probabilities and true labels.
```
Loss = -Σ y_true * log(y_pred)
```
- If model is confident and correct → loss is near 0
- If model is confident and wrong → loss is very high
- **Why?**: Penalizes confident wrong answers heavily

### 5. Standardization (Z-Score Normalization)

Before training, we standardize pixel values:
```
z = (x - mean) / (std + epsilon)
```
- Centers data around 0
- Gives unit variance
- **Why?**: Helps SGD converge faster and more stably

### Algorithm Summary

| Component | Algorithm/Method | Purpose |
|-----------|-----------------|---------|
| **Model** | 2-Layer Neural Network | Learn digit patterns |
| **Optimizer** | Stochastic Gradient Descent | Update weights to minimize error |
| **Learning** | Backpropagation | Calculate gradient of loss |
| **Activation** | ReLU / Softmax | Add non-linearity, get probabilities |
| **Loss** | Categorical Cross-Entropy | Measure prediction error |
| **Preprocessing** | Z-Score Standardization | Normalize input data |

---

## How the Neural Network Actually Works

1. **Input**: 784 pixel values (flattened 28×28 image)
2. **Hidden Layer 1**: 128 neurons each calculate weighted sum + ReLU
   - Neuron 1 might learn to detect horizontal lines
   - Neuron 2 might learn to detect curves
   - And so on...
3. **Hidden Layer 2**: 128 neurons combine patterns from layer 1
   - Might recognize shapes like loops, corners
4. **Output Layer**: 10 neurons (one per digit)
   - Each outputs a score
   - Softmax converts to probabilities
   - Highest probability = model's guess

During training, the model adjusts **weights** (connection strengths) and **biases** (thresholds) to minimize prediction errors.

---

## Tips for Understanding

- **Loss decreasing, accuracy increasing** = Model is learning ✓
- **Red labels in visualization** = Model made a mistake (compare to actual image)
- **Bar chart shows confidence**: If one bar is much taller, model is confident. If bars are similar, model is uncertain.
