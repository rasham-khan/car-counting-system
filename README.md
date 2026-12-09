# Chapter 11 — Multi-Road AI Car Counting System

This repository contains a beginner-oriented Windows package for road-line counting and road-to-road vehicle transition counting.

## Start here on a new computer

1. Download/extract the repository folder to Documents or Desktop.
2. Double-click `Setup-For-New-PC.bat` and keep internet access available while it installs.
3. When setup completes, open the **Car Counting System** desktop shortcut.

The installer creates a private Python 3.13 runtime in `.runtime`, installs CPU PyTorch and the Python dependencies, downloads the YOLO11m model to `Yolo-Weights`, and creates the shortcut. No Python environment or model must be installed beforehand. See [`README-NEW-PC.md`](README-NEW-PC.md) for full steps and troubleshooting, and [`TECHNICAL-PROJECT-GUIDE.docx`](TECHNICAL-PROJECT-GUIDE.docx) for the model and counting design.

## Requirements

- 64-bit Windows 10 or 11
- Internet for first-time setup
- About 5 GB of free disk space
- Permission to write to the extracted folder

CPU mode is the default. NVIDIA GPU support is optional and documented in the new-PC guide.

## Privacy and repository contents

The repository contains source code, setup scripts, tracker configurations, and documentation. It does not include video footage, exported results, saved JSON projects, model weights, a Python environment, or credentials. `.gitignore` excludes those local files; keep it in place before committing or pushing changes.

First-time setup downloads Python from python.org, PyTorch from its official CPU wheel index, Python libraries from package indexes, and the YOLO11m model through Ultralytics. Model and package downloads are not stored in Git.

## Compatibility

This installer targets 64-bit Windows. It is not a macOS/Linux installer, and the CPU-only setup is intended to run without an NVIDIA GPU. GPU acceleration requires a compatible NVIDIA GPU and driver.
