import os

# The M5 GPU multiplies multi-row float32 matrices at lower TF32 precision unless this is set
# before MLX starts. Rows of one pass must match single-row results when guesses are checked.
os.environ.setdefault("MLX_ENABLE_TF32", "0")
