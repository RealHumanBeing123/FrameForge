"""Exit code 0 when some ONNX Runtime package (processor, NVIDIA or DirectX version) is already installed. Used by install_and_run.bat."""
import sys
from importlib import metadata

names = {(d.metadata["Name"] or "").lower() for d in metadata.distributions()}
sys.exit(0 if any(n.startswith("onnxruntime") for n in names) else 1)
