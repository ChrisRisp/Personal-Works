import os, shutil, platform, subprocess
print("Python:", platform.python_version())
for pkg in ["numpy", "pydicom", "nibabel", "scipy", "matplotlib", "synapseclient"]:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "unknown")
        print(f"{pkg}: {ver}")
    except Exception as e:
        print(f"{pkg}: NOT INSTALLED ({e})")
dcm2niix = shutil.which("dcm2niix")
print("dcm2niix:", dcm2niix if dcm2niix else "NOT FOUND")
