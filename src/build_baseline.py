import tensorflow as tf
import numpy as np

from pathlib import Path
from dataset_pipeline import NUM_CLASSES, create_dataset

MODEL_PATH = Path("mobilenet_v2_fp32.keras")

SEED = 42

tf.keras.utils.set_random_seed(SEED)



original_model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Original model:", original_model.name)
print("Original output:", original_model.output_shape)


backbone = tf.keras.Model(
    inputs=original_model.input,
    outputs=original_model.layers[-2].output,
    name="mobilenetv2_backbone"
)

backbone.trainable = False

print("Backbone output:", backbone.output_shape)
print("Backbone parameters:", backbone.count_params())



inputs = tf.keras.Input(
    shape=(224, 224, 3),
    dtype=tf.float32,
    name="food_image"
)

features = backbone(inputs, training=False)

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax",
    name="food_classifier"
)(features)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="mobilenetv2_food11"
)


model.summary()

trainable_params = sum(
    np.prod(weight.shape)
    for weight in model.trainable_weights
)

non_trainable_params = sum(
    np.prod(weight.shape)
    for weight in model.non_trainable_weights
)

print("\n--- Food-11 Model Verification ---")

print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Total parameters:", model.count_params())
print("Trainable parameters:", trainable_params)
print("Non-trainable parameters:", non_trainable_params)





training_dataset = create_dataset("training")

images, labels = next(iter(training_dataset))

predictions = model(images, training=False)

probability_sums = tf.reduce_sum(
    predictions, axis=1
)

print("\n--- Food-11 Forward Pass ---")

print("Input shape:", images.shape)
print("Output shape:", predictions.shape)
print("Output dtype:", predictions.dtype)

print("Minimum probability:",
      tf.reduce_min(predictions).numpy())

print("Maximum probability:",
      tf.reduce_max(predictions).numpy())

print("All outputs finite:",
      tf.reduce_all(
          tf.math.is_finite(predictions)
      ).numpy())

print("Valid probability distributions:",
      np.allclose(
          probability_sums.numpy(),
          1.0,
          rtol=0,
          atol=1e-6
      ))




model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=False
    ),
    metrics=[
        tf.keras.metrics.SparseCategoricalAccuracy(
            name="accuracy"
        )
    ]
)

print("\n--- Model Compilation ---")
print("Optimizer:", type(model.optimizer).__name__)
print("Learning rate:", model.optimizer.learning_rate.numpy())
print("Loss function:", type(model.loss).__name__)