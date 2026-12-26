"""Turns speech into text for the transcription server"""
import os

# onnxruntime sends usage data to Microsoft otherwise. It only looks at this when it's
# imported, and this file always runs before that.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
