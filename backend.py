"""Choose backend before importing Keras."""
import importlib.util
import os
os.environ.setdefault('KERAS_BACKEND', 'tensorflow' if importlib.util.find_spec('tensorflow') else 'torch')
