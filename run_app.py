"""Launcher wrapper so preview tools can start the app without PYTHONPATH set."""
import sys

# Ensure user site-packages (where streamlit is installed) is on the path
sys.path.insert(0, r"C:\Users\blake\AppData\Roaming\Python\Python314\site-packages")

from streamlit.web import cli as stcli

sys.argv = [
    "streamlit", "run",
    r"C:\Users\blake\OneDrive\Documents\Claude\Claude Code\Masters 2026\src\app.py",
    "--server.port", "8501",
    "--server.headless", "true",
    "--server.fileWatcherType", "none",
]
sys.exit(stcli.main())
