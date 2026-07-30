
import tensorflow as tf
print("tf:", tf.__version__)
print("built_with_cuda:", tf.test.is_built_with_cuda())
print("gpus:", tf.config.list_physical_devices("GPU"))
