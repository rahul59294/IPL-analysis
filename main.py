import os
import sys


def run_streamlit_app():
    """
    Main entry point for the IPL Analytics project.
    Launches the modular Streamlit dashboard (streamlit_app.py).
    """
    print("Starting IPL Match & Auction Analytics Dashboard...")
    os.system(f"{sys.executable} -m streamlit run streamlit_app.py")


if __name__ == "__main__":
    run_streamlit_app()
