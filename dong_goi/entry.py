"""Điểm vào của file .exe. PyInstaller cần một FILE script, không chạy được kiểu `python -m gói.module`."""
import sys

from vision_toolkit.gui.viewer import main

sys.exit(main())
