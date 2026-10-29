/*
 * Shared helpers for building HTML strings safely.
 *
 * Rule: any value that comes from the server, the LLM, bank/email data or user input must go
 * through one of these helpers before it is interpolated into innerHTML / an HTML attribute /
 * an inline event handler -- or be rendered with textContent / DOM APIs instead.
 *
 *   escHtml(v)  text content AND quoted attribute values (escapes & < > " ' `)
 *   escAttr(v)  alias of escHtml, for readability at attribute call sites
 *   jsArg(v)    a JS string literal, HTML-escaped, for inline handlers:
 *               onclick="open(${jsArg(id)})"   (escHtml alone is NOT enough there: the
 *               browser decodes entities before the JS parser runs)
 *   cssColor(v) a #hex or plain named colour for style="..." contexts, else a safe default
 *   cssToken(v) restricts a value to [A-Za-z0-9_-] for use in class names
 */
(function (global) {
    'use strict';

    var ENTITIES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;', '`': '&#96;' };

    function escHtml(value) {
        if (value === null || value === undefined) return '';
        return String(value).replace(/[&<>"'`]/g, function (ch) { return ENTITIES[ch]; });
    }

    function jsArg(value) {
        return escHtml(JSON.stringify(value === null || value === undefined ? '' : String(value)));
    }

    function cssToken(value) {
        return String(value === null || value === undefined ? '' : value).replace(/[^A-Za-z0-9_-]/g, '');
    }

    var CSS_COLOR_RE = /^(?:#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})|[a-zA-Z]{3,20})$/;

    function cssColor(value) {
        var v = String(value === null || value === undefined ? '' : value).trim();
        return CSS_COLOR_RE.test(v) ? v : 'currentColor';
    }

    global.escHtml = escHtml;
    global.escAttr = escHtml;
    global.jsArg = jsArg;
    global.cssToken = cssToken;
    global.cssColor = cssColor;
})(window);
