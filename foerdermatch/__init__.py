"""FoerderMatch — RAG matching of clients to German subsidy programmes.

Importable as a package (e.g. from a Flask app):

    from foerdermatch.config import settings
    from foerdermatch.matching_engine import MatchingEngine

and still runnable standalone from inside the folder:

    python main.py demo
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))