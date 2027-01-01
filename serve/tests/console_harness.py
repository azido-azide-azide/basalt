"""Shared JavaScript loader for testing console internals in Node."""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NODE = shutil.which("node")
APP_JS = (ROOT / "serve" / "web" / "app.js").read_text(encoding="utf-8")
APP_CSS = (ROOT / "serve" / "web" / "app.css").read_text(encoding="utf-8")

# The console's files are wrapped IIFEs; unwrap lifts the view's code to the top level, as the page contract reads it.
# CRLF checkouts (Windows) keep a \r before every \n, which the \n-anchored wrapper lines would not strip, so unwrap normalizes first.
UNWRAP_JS = r"""const unwrap = src => src.replace(/\r\n/g, "\n").replace(/^(?:\(globalThis\.BTViews|const BTConsole\w+ = )[^\n]*\n/m, "").replace(/\nreturn \{[^\n]*\n\}\)\(\);\s*$/, "\n").replace(/^const \{[^\n]*\} = BTConsole\w+;\n/gm, "");   // the view's code at the top level, as the page contract reads it
const unwrapApp = app => unwrap(fs.readFileSync(app, "utf8"));   // the fork's single-file console
"""
