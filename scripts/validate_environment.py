import os
import sys
import platform

import psutil
import numpy
import pyspark
import tensorflow as tf

from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("BVA-Final-Environment-Validation")
    .master("local[4]")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("OS:", platform.platform())
print("Python:", sys.version)
print("Executable:", sys.executable)
print("CPU:", platform.processor())
print("Logical cores:", os.cpu_count())
print("RAM GiB:", round(psutil.virtual_memory().total / 1024**3, 2))
print("PySpark:", pyspark.__version__)
print("Spark:", spark.version)
print("Spark Master:", spark.sparkContext.master)
print("NumPy:", numpy.__version__)
print("TensorFlow:", tf.__version__)
print("TensorFlow GPUs:", tf.config.list_physical_devices("GPU"))

assert spark.range(100).count() == 100

spark.stop()

print("ENVIRONMENT_VALIDATION_OK")
