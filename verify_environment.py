
import sys
import platform

print("===== ENVIRONMENT CHECK =====")
print("Python version:", sys.version)
print("Python executable:", sys.executable)
print("System architecture:", platform.machine())

print("\n===== PACKAGE CHECK =====")

packages = [
    "tensorflow",
    "numpy",
    "pandas",
    "sklearn",
    "matplotlib",
    "cv2",
    "PIL",
    "psutil",
    "yaml",
    "tqdm",
    "pytest"
]

for package in packages:
    try:
        module = __import__(package)
        version = getattr(module, "__version__", "Version not available")
        print(f"{package}: SUCCESS ({version})")
    except Exception as error:
        print(f"{package}: FAILED ({error})")

print("\n===== TENSORFLOW CHECK =====")

try:
    import tensorflow as tf
    print("TensorFlow version:", tf.__version__)
    print("Available devices:", tf.config.list_physical_devices())
    print("TensorFlow test:", tf.reduce_sum([1, 2, 3]).numpy())
except Exception as error:
    print("TensorFlow test FAILED:", error)
