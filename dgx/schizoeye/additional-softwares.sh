set -e

# Packages that are hard to install from environment.yaml, installed into the activated environment.

# Do not remove flask and gunicorn: api.py runs on them.
echo "Installing Flask..."
pip install --no-cache-dir flask==3.1.2

echo "Installing gunicorn..."
pip install --no-cache-dir gunicorn==23.0.0
