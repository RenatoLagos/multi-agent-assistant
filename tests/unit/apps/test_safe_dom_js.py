"""Run static/safe-dom.js under node (skipped when node is not installed)."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from chief_of_staff.apps.api.main import STATIC_DIR

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

SCRIPT = r"""
const fs = require('fs');
const window = {};
new Function('window', fs.readFileSync(process.argv[1], 'utf8'))(window);
const decode = (s) => s
  .replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&lt;/g, '<')
  .replace(/&gt;/g, '>').replace(/&#96;/g, '`').replace(/&amp;/g, '&');
const original = "a'b\"</script> \u2028`${x}`\\";
const attr = window.jsArg(original);
// Browser order: the attribute value is entity-decoded, then evaluated as JS.
const evaluated = (0, eval)(decode(attr));
const colors = ['#fff', '#A1b2C3', '#a1b2c3dd', 'red', 'red;background:url(x)',
  '#ggg', 'x" onload="y', null];
console.log(JSON.stringify({
  roundTrip: evaluated === original,
  attrSafe: !/["'<>]/.test(attr.slice(attr.indexOf('&quot;') + 6, attr.lastIndexOf('&quot;'))),
  colors: colors.map(window.cssColor),
}));
"""


def test_js_helpers_under_node():
    out = subprocess.run(
        [NODE, "-e", SCRIPT, str(Path(STATIC_DIR) / "safe-dom.js")],
        capture_output=True, text=True, timeout=30, check=True,
    )
    data = json.loads(out.stdout)
    assert data["roundTrip"] is True
    assert data["attrSafe"] is True
    assert data["colors"] == [
        "#fff", "#A1b2C3", "#a1b2c3dd", "red",
        "currentColor", "currentColor", "currentColor", "currentColor",
    ]
