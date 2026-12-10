# Ensemble CNN for Fashion-MNIST Classification

## Objective
To develop an ensemble of five Convolutional Neural Networks (CNNs) for Fashion-MNIST image classification and compare their performance with a single CNN model.

## Dataset
Fashion-MNIST dataset was loaded using `keras.datasets.fashion_mnist.load_data()`.

- Training images selected: 50
- Testing images selected: 50
- Image dimensions: 28 × 28
- Number of classes: 10

## Data Preprocessing
1. Selected the first 50 training and testing records.
2. Normalized pixel values from 0–255 to 0–1.
3. Reshaped images into (28, 28, 1).
4. Split training data into 80% training and 20% validation.

## CNN Architecture
- Conv2D: 32 filters, 3 × 3 kernel, ReLU activation.
- MaxPooling2D: 2 × 2 pool size.
- Flatten layer.
- Dense layer: 10 neurons with Softmax activation.

**Optimizer:** Adam

**Loss Function:** Sparse Categorical Crossentropy

## Ensemble Method
- Created five CNN models.
- Generated bootstrap datasets using sampling with replacement.
- Trained each model for 3 epochs.
- Averaged prediction probabilities from all five models.

## Results

| Metric | Ensemble CNN | Single CNN |
|---|---:|---:|
| Validation Accuracy | 50% | 30% |
| Test Accuracy | 40% | 42% |

## Performance Comparison
The ensemble model achieved better validation accuracy than the single CNN model. However, the single CNN achieved slightly better test accuracy.

The results show that ensemble learning does not always guarantee better performance, particularly with a very small dataset.

## Conclusion
Successfully implemented an ensemble of five CNN models for Fashion-MNIST classification using TensorFlow and Keras. Compared ensemble predictions with a single CNN and visualized their performance using a bar chart.

## Technologies Used
- Python
- TensorFlow / Keras
- NumPy
- Scikit-learn
- Matplotlib

## Performance Comparison

The following graph compares the validation and testing
accuracy of the Ensemble CNN and Single CNN models.

![Accuracy Comparison](images/ensemble.png)