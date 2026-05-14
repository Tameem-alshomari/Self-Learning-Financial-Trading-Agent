import os
import sys

# Add common system DLL directories
dll_dirs = [
    r"C:\Windows\System32",
    r"C:\Windows\SysWOW64",
    r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Redist\MSVC\v143",
    r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Redist\MSVC\v143",
]
for d in dll_dirs:
    if os.path.exists(d):
        os.add_dll_directory(d)

# Now try importing torch
import torch
print("Torch version:", torch.__version__)