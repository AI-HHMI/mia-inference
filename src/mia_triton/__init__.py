"""Shared server-side code for the Triton models in `model_repository/`.

This package runs inside the Triton container only (it imports torch and
`triton_python_backend_utils`). The image puts `src/` on PYTHONPATH.
"""
