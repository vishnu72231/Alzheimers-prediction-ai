import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
import numpy as np

x_train = np.random.rand(100, 64, 64)
y_train = np.random.randint(0, 2, 100)

model = Sequential([
    Flatten(input_shape=(64, 64)),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(x_train, y_train, epochs=5)

print("Model Training Complete")
