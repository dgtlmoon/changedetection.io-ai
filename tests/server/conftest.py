"""The container's code is in price-finder-ml-server/, as it is in the image: `app` and `train` are imported from there"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'price-finder-ml-server'))
