import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

# Select first 50 records
x_train = x_train[:50]
y_train = y_train[:50]

x_test = x_test[:50]
y_test = y_test[:50]

print("Training data:", x_train.shape)
print("Testing data:", x_test.shape)
x_train = x_train / 255.0
x_test = x_test / 255.0

print("Minimum pixel value:", x_train.min())
print("Maximum pixel value:", x_train.max())
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

print("Training shape:", x_train.shape)
print("Testing shape:", x_test.shape)
x_train, x_val, y_train, y_val = train_test_split(
    x_train, y_train,
    test_size=0.2,
    random_state=42
)

print("Training shape:", x_train.shape)
print("Validation shape:", x_val.shape)
print("Testing shape:", x_test.shape)
def create_cnn_model():

    model = keras.Sequential([
        keras.layers.Conv2D(
            32, (3, 3),
            activation='relu',
            input_shape=(28, 28, 1)
        ),

        keras.layers.MaxPooling2D(pool_size=(2, 2)),

        keras.layers.Flatten(),

        keras.layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model
model = create_cnn_model()

model.summary()
ensemble_models = []

for i in range(5):

    print("Training Model", i + 1)

    # Create bootstrap dataset
    indices = np.random.choice(
        len(x_train),
        size=len(x_train),
        replace=True
    )

    x_bootstrap = x_train[indices]
    y_bootstrap = y_train[indices]

    # Create a new CNN model
    model = create_cnn_model()

    # Train the model
    model.fit(
        x_bootstrap,
        y_bootstrap,
        epochs=3,
        verbose=1
    )

    ensemble_models.append(model)

print("Ensemble training completed!")
# Get predictions from all 5 models
val_predictions = []

for model in ensemble_models:
    predictions = model.predict(x_val)
    val_predictions.append(predictions)

# Average probabilities
ensemble_val_predictions = np.mean(val_predictions, axis=0)

# Get predicted classes
val_predicted_classes = np.argmax(
    ensemble_val_predictions, axis=1
)

# Calculate accuracy
ensemble_val_accuracy = np.mean(
    val_predicted_classes == y_val
)

print("Ensemble Validation Accuracy:",
      ensemble_val_accuracy)
test_predictions = []

for model in ensemble_models:
    predictions = model.predict(x_test)
    test_predictions.append(predictions)

# Average probabilities
ensemble_test_predictions = np.mean(
    test_predictions, axis=0
)

# Get predicted classes
test_predicted_classes = np.argmax(
    ensemble_test_predictions, axis=1
)

# Calculate accuracy
ensemble_test_accuracy = np.mean(
    test_predicted_classes == y_test
)

print("Ensemble Test Accuracy:",
      ensemble_test_accuracy)
# Create a single CNN model
single_model = create_cnn_model()

# Train using the full training dataset
single_model.fit(
    x_train,
    y_train,
    epochs=3,
    validation_data=(x_val, y_val)
)
single_val_loss, single_val_accuracy = single_model.evaluate(
    x_val, y_val, verbose=0
)

print("Single Model Validation Accuracy:",
      single_val_accuracy)
single_test_loss, single_test_accuracy = single_model.evaluate(
    x_test, y_test, verbose=0
)

print("Single Model Test Accuracy:",
      single_test_accuracy)
print("\n----- PERFORMANCE COMPARISON -----")

print("Ensemble Validation Accuracy:",
      ensemble_val_accuracy * 100, "%")

print("Ensemble Test Accuracy:",
      ensemble_test_accuracy * 100, "%")

print("Single Model Validation Accuracy:",
      single_val_accuracy * 100, "%")

print("Single Model Test Accuracy:",
      single_test_accuracy * 100, "%")

# Plot comparison
models = ['Ensemble CNN', 'Single CNN']

validation = [
    ensemble_val_accuracy * 100,
    single_val_accuracy * 100
]

testing = [
    ensemble_test_accuracy * 100,
    single_test_accuracy * 100
]

x = np.arange(len(models))
width = 0.35

plt.bar(x - width/2, validation, width,
        label='Validation Accuracy')

plt.bar(x + width/2, testing, width,
        label='Test Accuracy')

plt.xlabel('Models')
plt.ylabel('Accuracy (%)')
plt.title('Ensemble CNN vs Single CNN')
plt.xticks(x, models)
plt.legend()
plt.show()
plt.savefig("images/ensemble.png")
plt.show()