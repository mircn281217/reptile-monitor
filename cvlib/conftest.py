# Lets the tests import the modules that sit next to this file (zones.py, kinematics.py, ...).
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
