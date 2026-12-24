#!/bin/bash

echo "==================================================="
echo " ABI-Pipeline - Local Environment Setup (Unix) "
echo "==================================================="
echo

# Check for Python 3
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] python3 could not be found. Please install Python 3.10 or newer."
    exit 1
fi

VENV_DIR="$(pwd)/.venv"
echo
echo "This will install the dependencies needed for ABI-Pipeline in:"
echo "  $VENV_DIR"
echo "Estimated download/disk size is under 400 MB."
read -r -p "Proceed? [Y/n]: " PROCEED
PROCEED_LC=$(printf '%s' "$PROCEED" | tr '[:upper:]' '[:lower:]')
if [ "$PROCEED_LC" = "n" ] || [ "$PROCEED_LC" = "no" ]; then
    echo
    echo "Setup cancelled. Nothing was installed."
    exit 0
fi
echo

# Create virtual environment if it doesn't exist
if [ -d ".venv" ]; then
    echo "[INFO] Found an existing .venv folder. Upgrading dependencies..."
else
    echo "[INFO] Creating virtual environment in .venv..."
    python3 -m venv .venv
    if [ $? -ne 0 ]; then
        echo "[ERROR] Failed to create virtual environment."
        exit 1
    fi
fi

echo "[INFO] Upgrading pip..."
.venv/bin/python -m pip install --upgrade pip

echo "[INFO] Installing requirements..."
.venv/bin/python -m pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "[ERROR] Dependency installation failed."
    exit 1
fi

# Ensure startup script is executable
if [ -f "start.sh" ]; then
    chmod +x start.sh
fi

echo
echo "==================================================="
echo " Setup Completed Successfully!"
echo " You can now start the application using ./start.sh"
echo "==================================================="
echo
read -r -p "Launch ABI-Pipeline now? [Y/n]: " LAUNCH
LAUNCH_LC=$(printf '%s' "$LAUNCH" | tr '[:upper:]' '[:lower:]')
if [ "$LAUNCH_LC" != "n" ] && [ "$LAUNCH_LC" != "no" ]; then
    if [ -f "start.sh" ]; then
        ./start.sh
    else
        echo "[WARNING] start.sh not found next to setup.sh."
    fi
fi