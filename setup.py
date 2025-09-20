#!/usr/bin/env python3
"""
Setup script for the transcription project.
This script handles the initial setup including downloading spaCy models.
Uses uv for fast Python package management.
"""

import subprocess
import sys
import os
import shutil

def run_command(command):
    """Run a shell command and handle errors."""
    print(f"Running: {command}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ Success: {command}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error running {command}: {e}")
        print(f"Error output: {e.stderr}")
        return False

def check_uv_installed():
    """Check if uv is installed and install if not."""
    if shutil.which("uv"):
        print("✓ uv is already installed")
        return True
    
    print("📦 Installing uv...")
    install_commands = [
        "curl -LsSf https://astral.sh/uv/install.sh | sh",
        "pip install uv"  # Fallback
    ]
    
    for cmd in install_commands:
        if run_command(cmd):
            # Check if uv is now available
            if shutil.which("uv"):
                print("✓ uv installed successfully")
                return True
    
    print("❌ Failed to install uv. Please install manually: https://docs.astral.sh/uv/getting-started/installation/")
    return False

def main():
    """Main setup function."""
    print("🚀 Setting up Transcription Project with uv...")
    
    # Check and install uv if needed
    if not check_uv_installed():
        print("❌ Cannot proceed without uv")
        return False
    
    # Create virtual environment with uv
    print("\n🐍 Creating virtual environment...")
    if not run_command("uv venv"):
        print("❌ Failed to create virtual environment")
        return False
    
    # Install Python dependencies with uv from pyproject.toml
    print("\n📦 Installing Python dependencies with uv...")
    if not run_command("uv pip install -e ."):
        print("❌ Failed to install Python dependencies")
        return False
    
    # Download spaCy English model
    print("\n🧠 Downloading spaCy English model...")
    if not run_command("uv run python -m spacy download en_core_web_sm"):
        print("❌ Failed to download spaCy model")
        return False
    
    # Create necessary directories
    print("\n📁 Creating directories...")
    directories = ["audio_files", "output", "temp", "logs"]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}")
    
    print("\n✅ Setup completed successfully!")
    print("\nNext steps:")
    print("1. Place your audio files in the 'audio_files' directory")
    print("2. Run: python transcribe.py <audio_file_path>")
    print("3. Check the 'output' directory for results")

if __name__ == "__main__":
    main()
