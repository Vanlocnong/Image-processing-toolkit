"""Chạy khi gõ:  python -m vision_toolkit

`python -m <package>` tìm file __main__.py bên trong package và chạy nó với __name__ == "__main__".
"""
import sys

from vision_toolkit.doctor import main

if __name__ == "__main__":
    sys.exit(main())
