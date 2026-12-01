"""sheetengine: a reactive spreadsheet formula engine.

Pure standard-library implementation with a hand-written lexer,
recursive-descent parser (AST), evaluator and dependency graph.
"""

from .engine import Spreadsheet
from .errors import CellError

__all__ = ["Spreadsheet", "CellError"]
__version__ = "1.0.0"
