# Lets `pytest` from the repository root import the uploaded reference package (audit D8).
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
