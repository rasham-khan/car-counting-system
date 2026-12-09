# Chapter 11 — Car Counting System for a New Windows PC

This edition is prepared for a beginner using a **64-bit Windows 10 or Windows 11 computer** that has no Python installation and no YOLO model. It installs a private copy of Python and all required libraries inside this folder, downloads the YOLO11m model, and creates a desktop shortcut. It does not change the computer's global Python installation or PATH.

## What the new computer needs

- 64-bit Windows 10/11
- Internet access for first-time setup (Python, PyTorch, libraries, and model downloads)
- At least 5 GB of free disk space for setup and package caches
- A regular Windows user account with permission to write to the extracted folder
- A traffic video file to analyze

The app is configured for CPU operation out of the box. An NVIDIA GPU is optional. CPU-only machines do not need a GPU driver. Processing may be slower on CPU.

## Install and open the app

1. Copy the complete **Chapter 11 - Car Count System** folder to the new computer. A USB drive or a ZIP file transfer works. Do not copy only the `.bat` file; all folders and files must stay together.
2. If you received a ZIP, right-click it, choose **Extract All**, and extract the folder to Documents or Desktop. Do not extract it inside `Program Files`.
3. Open the extracted folder.
4. Double-click **Setup-For-New-PC.bat**. If Windows asks whether to allow the setup script, choose Run/Yes only when you trust the package source.
5. Keep the setup window open. It downloads and installs Python privately, installs the CPU build of PyTorch and the app's Python packages, downloads YOLO11m, and creates a desktop shortcut. The first setup may take several minutes.
6. When the window says **SETUP COMPLETE**, double-click **Car Counting System** on the desktop. You can also open **Start-Car-Counting-System.bat** in the project folder.
7. In the app, click **Open Video**, choose your traffic video, draw road lines, then click **Start**.

If setup is interrupted by a lost connection, reconnect to the internet and run **Setup-For-New-PC.bat** again. The setup is safe to rerun. Details are written to `SETUP-LOG.txt`.

## What setup downloads

The setup script fetches the official Python 3.13.17 64-bit Windows installer from python.org and installs Python locally in `.runtime`. It installs PyTorch and TorchVision from the official CPU wheel index, then installs the packages listed in `requirements.txt`. Finally, Ultralytics downloads `yolo11m.pt` into `Yolo-Weights` on first use. These downloads are performed by the setup script; the user does not need to search for or manually download model files.

After first-time setup, the app runs without internet for local video counting, provided the folder remains intact. Internet is needed again only to install/update dependencies or download a different model.

## Optional NVIDIA GPU setup

CPU mode is the default and is the simplest choice for a new device. To use an NVIDIA GPU, first install a current NVIDIA graphics driver from the computer/GPU manufacturer's official support page and restart Windows. Then run `Enable-NVIDIA-GPU.bat` from this folder. It installs the CUDA-enabled PyTorch build used by this project. In the app, select **Auto** or **GPU**. GPU installation is optional; do not run it on a device without an NVIDIA GPU.

## Counting workflow

1. Open a video.
2. Optional: select **Draw mask polygon**, click at least three points around the region to analyze, and press Enter or right-click to finish. With no mask, the full frame is analyzed.
3. Select **Draw counting line**, click the line's two endpoints, and provide a road/lane name. Add a line at every checkpoint that should count vehicles.
4. For ordinary directional counts, use **Line crossings** mode. For transitions, draw uniquely named lines (for example `Road 1` and `Road 2`) and view the **Road to road** tab. A transition is recorded when the same tracked vehicle crosses those lines in that order.
5. Click **Start**. Use Pause/Resume or Stop as needed.
6. Export count summaries or crossing records to CSV. Use Save Project to preserve the setup and results.

## Folder contents

- `app.py` — desktop application
- `trackers` — ByteTrack and BoT-SORT tracking profiles
- `requirements.txt` — package list installed by setup
- `Setup-For-New-PC.bat` — beginner one-click setup entry point
- `Setup-For-New-PC.ps1` — downloads and installs the private runtime, libraries, and model
- `Start-Car-Counting-System.bat` — opens the installed app, and starts setup if needed
- `Enable-NVIDIA-GPU.bat` — optional CUDA PyTorch installer
- `Yolo-Weights` — downloaded model storage
- `.runtime` — private Python installation and packages created by setup
- `START-HERE.txt` — short install checklist
- `TECHNICAL-PROJECT-GUIDE.docx` — system and model reference with a note pointing new users to the Chapter 11 installer

Keep these folders together. Do not move or delete `.runtime`, `trackers`, or `Yolo-Weights` after setup. Save user videos and project files wherever you prefer; they do not need to be placed in the application folder.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| Setup cannot download Python or packages | Check internet access, date/time, and any company firewall/proxy. Rerun setup and inspect `SETUP-LOG.txt`. |
| Windows says setup failed | Read the last error in `SETUP-LOG.txt`. Keep the complete Chapter 11 folder extracted before rerunning. |
| Model missing | Connect to the internet and rerun `Setup-For-New-PC.bat`; it downloads `yolo11m.pt`. |
| Video will not open | Try an MP4/AVI/MOV/MKV/M4V file. Some unusual codecs may need the video converted to H.264 MP4. |
| GPU error | Choose Auto or CPU, or install/update the NVIDIA driver and rerun `Enable-NVIDIA-GPU.bat`. |
| No road transitions | Draw at least two differently named lines. The same track ID must cross both in sequence. |

## Important notes

The application uses pretrained YOLO classes for bicycle, car, motorcycle, bus, and truck. Its `Light Vehicle` category is the COCO `car` class and does not separate sedan, SUV, pickup, or van. Road transitions depend on the tracker retaining the same temporary ID between lines. Camera angle, occlusion, image quality, masks, and line placement affect results. Review sample videos manually before relying on the totals.

The startup installer needs internet and disk space. Setup does not install Python globally or configure the Windows PATH. The new computer does not need Python, pip, PyTorch, Ultralytics, OpenCV, or a downloaded model beforehand.
