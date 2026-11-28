#!/bin/zsh
# Double-click to open the SmartFeed AI notebook in JupyterLab (in Google Chrome).
cd ~/Documents/smartfeed-ai || exit 1
source .venv/bin/activate
jupyter lab notebooks/01_eda.ipynb --ServerApp.browser='open -a "Google Chrome" %s'
