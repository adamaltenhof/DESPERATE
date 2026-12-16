"""Kept so scripts that add this folder to sys.path keep working; the code is in src/desperate/."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

from desperate.functions import *  # noqa: E402,F401,F403
