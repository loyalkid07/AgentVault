"""Test bootstrap for optional runtime dependencies."""

import sys
from unittest.mock import MagicMock

try:
    import litellm  # noqa: F401
except ImportError:
    sys.modules["litellm"] = MagicMock()
