
import tensorflow as tf

print("TensorFlow:", tf.__version__)

model = tf.keras.applications.MobileNetV2(
    weights="imagenet",
    include_top=True
)

print("MobileNetV2 loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

model.save("mobilenet_v2_fp32.keras")

print("FP32 model saved successfully!")
