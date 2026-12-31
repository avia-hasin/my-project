"""User interface module for receiving questions and displaying answers."""

import base64
from collections.abc import Iterator
from datetime import datetime
import html
import logging
from pathlib import Path
import re
from typing import Any

import gradio as gr

from agent import (
    AgentError,
    LLMServiceError,
    MissingAPIKeyError,
    RegulationAnswer,
    answer_question,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGO_PATH = PROJECT_ROOT / "assets" / "logo.png"

MAX_QUESTION_LENGTH = 500
MAX_HISTORY_MESSAGES = 20
DEFAULT_CONCURRENCY_LIMIT = 3
MAX_QUEUE_SIZE = 20

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "איחרתי ב-20 דקות למבחן, מותר להיכנס?",
    "עד מתי אפשר להירשם למועד ב' ואיך?",
    "איך מגישים ערעור על ציון ותוך כמה זמן?",
    "מה התנאים לקבלת פטור מקורס קודש?",
)

_SECTION_PREFIX_RE = re.compile(
    r"^(?:Section|סעיף)\s+(\d+(?:\.\d+)*)(?:\s*[-–—:]\s*(.+))?$",
    re.IGNORECASE,
)
_BARE_SECTION_NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)$")
_INLINE_SECTION_RE = re.compile(
    r"(?<!\w)(?:Section\s+\d+(?:\.\d+)*|\d+\.\d+(?:\.\d+)*)(?!\w)"
)
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")

_USER_AVATAR_SVG = (
    '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" '
    'stroke="#FFFFFF" stroke-width="1.9" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>'
    '<circle cx="12" cy="7" r="4"/>'
    "</svg>"
)

_BOT_AVATAR_SVG = (
    '<svg viewBox="0 0 36 36" width="34" height="34" fill="none" aria-hidden="true">'
    '<circle cx="18" cy="4.5" r="2.2" fill="#E0AC45"/>'
    '<path d="M18 6.7V11" stroke="#5374C7" stroke-width="2" stroke-linecap="round"/>'
    '<rect x="6" y="11" width="24" height="17" rx="6" fill="url(#talbotBotGrad)"/>'
    '<rect x="3" y="16.5" width="3" height="6" rx="1.5" fill="#4C6BC0"/>'
    '<rect x="30" y="16.5" width="3" height="6" rx="1.5" fill="#6F5CC2"/>'
    '<circle cx="13.5" cy="18.2" r="2" fill="#FFFFFF"/>'
    '<circle cx="22.5" cy="18.2" r="2" fill="#FFFFFF"/>'
    '<path d="M14.2 23.2c1.1 1.2 2.4 1.7 3.8 1.7s2.7-.5 3.8-1.7" '
    'stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round"/>'
    '<path d="M14.5 28h7l-3.5 3.8L14.5 28z" fill="#5D67C2"/>'
    "<defs>"
    '<linearGradient id="talbotBotGrad" x1="6" y1="11" x2="30" y2="28" gradientUnits="userSpaceOnUse">'
    '<stop stop-color="#3B82F6"/>'
    '<stop offset="1" stop-color="#6D5BD0"/>'
    "</linearGradient>"
    "</defs>"
    "</svg>"
)

_COPY_ICON_SVG = (
    '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" '
    'stroke="currentColor" stroke-width="1.9" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<rect x="9" y="9" width="13" height="13" rx="2"/>'
    '<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>'
    "</svg>"
)

_THUMB_UP_SVG = (
    '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" '
    'stroke="currentColor" stroke-width="1.9" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<path d="M7 10v12"/>'
    '<path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"/>'
    "</svg>"
)

_THUMB_DOWN_SVG = (
    '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" '
    'stroke="currentColor" stroke-width="1.9" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<path d="M17 14V2"/>'
    '<path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"/>'
    "</svg>"
)

_BELL_ICON_SVG = (
    '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" '
    'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/>'
    '<path d="M13.73 21a2 2 0 0 1-3.46 0"/>'
    "</svg>"
)

_HELP_ICON_SVG = (
    '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" '
    'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/>'
    '<path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>'
    '<line x1="12" y1="17" x2="12.01" y2="17"/>'
    "</svg>"
)

_GREETING_USER_SVG = (
    '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" '
    'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>'
    '<circle cx="12" cy="7" r="4"/>'
    "</svg>"
)

HEAD_HTML = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Rubik:wght@400;500;600;700&display=swap" rel="stylesheet">
<meta name="theme-color" content="#1B315E">
"""

APP_JS = """
() => {
  document.documentElement.dir = "rtl";
  document.documentElement.lang = "he";

  if (window.__talbotBound) return;
  window.__talbotBound = true;

  function closeHelpPopover() {
    const popover = document.getElementById("talbot-help-popover");
    const btn = document.getElementById("talbot-help-btn");
    if (popover) popover.hidden = true;
    if (btn) btn.setAttribute("aria-expanded", "false");
  }

  document.addEventListener("click", (event) => {
    const helpBtn = event.target.closest("#talbot-help-btn");
    if (helpBtn) {
      const popover = document.getElementById("talbot-help-popover");
      if (popover) {
        const willOpen = popover.hidden;
        popover.hidden = !willOpen;
        helpBtn.setAttribute("aria-expanded", willOpen ? "true" : "false");
      }
      return;
    }

    const closeBtn = event.target.closest("#talbot-help-close");
    if (closeBtn) {
      closeHelpPopover();
      return;
    }

    if (!event.target.closest("#talbot-help-popover")) {
      closeHelpPopover();
    }

    const copyBtn = event.target.closest(".talbot-copy-btn");
    if (copyBtn) {
      const text = copyBtn.getAttribute("data-copy-text") || "";
      const labelEl = copyBtn.querySelector(".talbot-copy-label");
      const showCopied = () => {
        if (!labelEl) return;
        const original = labelEl.getAttribute("data-original") || labelEl.textContent;
        labelEl.setAttribute("data-original", original);
        labelEl.textContent = "הועתק";
        copyBtn.classList.add("is-copied");
        window.setTimeout(() => {
          labelEl.textContent = original;
          copyBtn.classList.remove("is-copied");
        }, 1800);
      };

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(showCopied).catch(() => {
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          try { document.execCommand("copy"); showCopied(); } catch (_) {}
          document.body.removeChild(ta);
        });
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand("copy"); showCopied(); } catch (_) {}
        document.body.removeChild(ta);
      }
      return;
    }

    const thumbBtn = event.target.closest(".talbot-thumb-btn");
    if (thumbBtn) {
      const group = thumbBtn.closest(".talbot-feedback-group");
      const wasActive = thumbBtn.classList.contains("is-active");
      if (group) {
        group.querySelectorAll(".talbot-thumb-btn").forEach((btn) => {
          btn.classList.remove("is-active");
          btn.setAttribute("aria-pressed", "false");
        });
      }
      if (!wasActive) {
        thumbBtn.classList.add("is-active");
        thumbBtn.setAttribute("aria-pressed", "true");
      }
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closeHelpPopover();
    }
  });

  const scrollChatToBottom = () => {
    const viewport = document.getElementById("talbot-chat-viewport");
    if (viewport) {
      viewport.scrollTop = viewport.scrollHeight;
    }
  };

  const observer = new MutationObserver(() => {
    scrollChatToBottom();
  });

  const attachObserver = () => {
    const host = document.getElementById("talbot-chat-host");
    if (host) {
      observer.observe(host, { childList: true, subtree: true });
      scrollChatToBottom();
      return true;
    }
    return false;
  };

  if (!attachObserver()) {
    window.setTimeout(attachObserver, 400);
  }
}
"""

APP_CSS = """
:root,
html,
body,
.gradio-container {
  --talbot-page-bg: #F0F3F9;
  --talbot-surface: #FFFFFF;
  --talbot-navy: #1B315E;
  --talbot-navy-hover: #132549;
  --talbot-bot-bg: #EEF2F9;
  --talbot-gold: #E0AC45;
  --talbot-text: #1B2430;
  --talbot-text-muted: #52627A;
  --talbot-border: #DCE3EE;
  --talbot-border-input: #CBD5E1;
  --talbot-green: #22C55E;
  --talbot-error-bg: #FDF2F2;
  --talbot-error-border: #DC2626;
  --talbot-error-text: #991B1B;
  font-family: "Rubik", sans-serif !important;
  color: var(--talbot-text) !important;
  background-color: var(--talbot-page-bg) !important;
}

html,
body,
gradio-app {
  direction: rtl !important;
  text-align: right !important;
  margin: 0 !important;
  padding: 0 !important;
  width: 100% !important;
  max-width: 100vw !important;
  min-height: 100vh !important;
  background-color: var(--talbot-page-bg) !important;
  overflow-x: hidden !important;
}

gradio-app {
  display: flex !important;
  flex-direction: column !important;
}

.gradio-container {
  direction: rtl !important;
  text-align: right !important;
  max-width: 100% !important;
  width: 100% !important;
  min-height: 100vh !important;
  margin: 0 !important;
  padding: 0 !important;
  background-color: var(--talbot-page-bg) !important;
  box-sizing: border-box !important;
  display: flex !important;
  flex-direction: column !important;
  flex: 1 0 auto !important;
}

.gradio-container * {
  font-family: "Rubik", sans-serif;
  box-sizing: border-box;
}

.gradio-container,
.gradio-container.app,
.gradio-container .app,
.gradio-container .app.fillable,
div.app.fillable,
.gradio-container .main,
.gradio-container .main > .wrap,
.gradio-container .contain {
  max-width: 100% !important;
  width: 100% !important;
  min-width: 0 !important;
  min-height: 100vh !important;
  padding: 0 !important;
  margin: 0 !important;
  gap: 0 !important;
  display: flex !important;
  flex-direction: column !important;
  flex: 1 0 auto !important;
}

.gradio-container .gradio-html,
.gradio-container .html-container,
.gradio-container .block,
.gradio-container .form,
.gradio-container .column,
.gradio-container .row {
  min-width: 0 !important;
  max-width: 100% !important;
}

/* Strip Gradio default block borders/padding from layout wrappers */
.talbot-bare {
  padding: 0 !important;
  margin: 0 !important;
  width: 100% !important;
  max-width: 100% !important;
  min-width: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  overflow: visible !important;
}

/* 1. White Header Bar */
.talbot-header {
  position: relative;
  direction: rtl !important;
  text-align: right !important;
  width: 100%;
  background-color: var(--talbot-surface);
  border-bottom: 1px solid #E3E8F2;
  box-shadow: 0 1px 4px rgba(27, 49, 94, 0.04);
  padding: 12px 32px;
  z-index: 20;
}

.talbot-header-inner {
  direction: rtl !important;
  width: 100%;
  max-width: 1440px;
  margin: 0 auto;
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: space-between;
  gap: 18px;
}

.talbot-header-right {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 16px;
  min-width: 0;
  flex-wrap: nowrap;
}

.talbot-logo-group {
  display: inline-flex;
  flex-direction: row;
  align-items: center;
  gap: 9px;
  flex-shrink: 0;
}

.talbot-logo-img {
  height: 36px;
  width: auto;
  display: block;
  object-fit: contain;
}

.talbot-logo-text {
  display: flex;
  flex-direction: column;
  font-size: 12.5px;
  font-weight: 600;
  line-height: 1.08;
  color: var(--talbot-navy);
  text-align: right;
  white-space: nowrap;
}

.talbot-header-divider {
  width: 1px;
  height: 38px;
  background-color: #D8E0EC;
  flex-shrink: 0;
}

.talbot-brand-block {
  display: flex;
  flex-direction: column;
  gap: 1px;
  flex-shrink: 0;
}

.talbot-brand-title {
  margin: 0;
  font-size: 22px;
  font-weight: 700;
  line-height: 1.15;
  color: var(--talbot-navy);
  letter-spacing: -0.01em;
}

.talbot-brand-subtitle {
  margin: 0;
  font-size: 12.5px;
  font-weight: 400;
  line-height: 1.2;
  color: var(--talbot-text-muted);
  white-space: nowrap;
}

.talbot-header-desc {
  margin: 0;
  padding-inline-start: 14px;
  font-size: 13.5px;
  font-weight: 400;
  line-height: 1.4;
  color: #465770;
}

.talbot-header-left {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 16px;
  flex-shrink: 0;
}

.talbot-status-pill {
  display: inline-flex;
  flex-direction: row;
  align-items: center;
  gap: 8px;
  padding: 6px 14px;
  border-radius: 999px;
  background-color: #F1F5FA;
  border: 1px solid #DCE4F0;
  font-size: 12.5px;
  font-weight: 500;
  color: #364761;
  white-space: nowrap;
}

.talbot-status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background-color: var(--talbot-green);
  flex-shrink: 0;
}

.talbot-greeting {
  display: inline-flex;
  flex-direction: row;
  align-items: center;
  gap: 6px;
  font-size: 13.5px;
  font-weight: 500;
  color: #24344D;
  white-space: nowrap;
}

.talbot-header-icons {
  display: inline-flex;
  flex-direction: row;
  align-items: center;
  gap: 10px;
}

.talbot-icon-static {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 32px;
  height: 32px;
  color: var(--talbot-navy);
}

.talbot-help-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 32px;
  height: 32px;
  padding: 0;
  border: none;
  border-radius: 50%;
  background: transparent;
  color: var(--talbot-navy);
  cursor: pointer;
  transition: background-color 0.15s ease;
}

.talbot-help-btn:hover {
  background-color: #EEF2F9;
}

.talbot-help-popover {
  position: absolute;
  top: calc(100% + 8px);
  left: 32px;
  width: 320px;
  max-width: calc(100vw - 24px);
  background-color: var(--talbot-surface);
  border: 1px solid #D5DEE8;
  border-radius: 12px;
  box-shadow: 0 10px 28px rgba(27, 49, 94, 0.14);
  padding: 14px 16px;
  z-index: 40;
  text-align: right;
  direction: rtl;
}

.talbot-help-popover[hidden] {
  display: none !important;
}

.talbot-help-popover-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 8px;
}

.talbot-help-popover-title {
  margin: 0;
  font-size: 14.5px;
  font-weight: 600;
  color: var(--talbot-navy);
}

.talbot-help-close {
  background: transparent;
  border: none;
  color: var(--talbot-text-muted);
  font-size: 18px;
  line-height: 1;
  cursor: pointer;
  padding: 2px 6px;
  border-radius: 6px;
}

.talbot-help-close:hover {
  background-color: #EEF2F9;
  color: var(--talbot-navy);
}

.talbot-help-popover p {
  margin: 0 0 6px 0;
  font-size: 13.5px;
  line-height: 1.5;
  color: var(--talbot-text);
}

.talbot-help-popover p:last-child {
  margin-bottom: 0;
  color: var(--talbot-text-muted);
  font-size: 12.5px;
}

/* 2. Centered Main Area & White Chat Card (~70% width) */
.talbot-main {
  width: 70% !important;
  max-width: 1060px !important;
  margin: 30px auto 24px !important;
  padding: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  gap: 16px !important;
  flex: 1 0 auto !important;
}

.talbot-card {
  width: 100% !important;
  background-color: var(--talbot-surface) !important;
  border: 1px solid #E3E8F2 !important;
  border-radius: 18px !important;
  box-shadow: 0 8px 28px rgba(27, 49, 94, 0.07) !important;
  padding: 0 !important;
  gap: 0 !important;
  overflow: hidden !important;
}

/* Chat Transcript Area */
#talbot-chat-host {
  width: 100% !important;
  padding: 0 !important;
  margin: 0 !important;
  background: transparent !important;
  border: none !important;
}

.talbot-chat-viewport {
  min-height: 360px;
  max-height: 52vh;
  overflow-y: auto;
  padding: 26px 28px 22px;
  display: flex;
  flex-direction: column;
  gap: 20px;
  direction: rtl;
}

/* 3. User & Bot Bubbles */
.talbot-msg-row {
  display: flex;
  flex-direction: row;
  align-items: flex-start;
  gap: 12px;
  width: 100%;
}

.talbot-user-row {
  justify-content: flex-start;
}

.talbot-bot-row {
  justify-content: flex-end;
}

.talbot-avatar-user {
  width: 36px;
  height: 36px;
  border-radius: 50%;
  background-color: var(--talbot-navy);
  color: #FFFFFF !important;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  margin-top: 2px;
}

.talbot-avatar-user svg {
  stroke: #FFFFFF !important;
}

.talbot-avatar-bot {
  width: 36px;
  height: 36px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  margin-top: 2px;
}

.talbot-bubble-user {
  background-color: var(--talbot-navy);
  color: #FFFFFF;
  border-radius: 14px;
  padding: 13px 18px 10px;
  max-width: 72%;
  min-width: 140px;
  box-shadow: 0 2px 8px rgba(27, 49, 94, 0.14);
}

.talbot-user-text {
  margin: 0;
  font-size: 15.5px;
  font-weight: 400;
  line-height: 1.55;
  color: #FFFFFF;
  white-space: pre-wrap;
  word-break: break-word;
  unicode-bidi: plaintext;
}

.talbot-user-time {
  margin-top: 6px;
  font-size: 11.5px;
  line-height: 1;
  color: rgba(255, 255, 255, 0.68);
  text-align: left;
  direction: ltr;
}

.talbot-bubble-bot {
  background-color: var(--talbot-bot-bg);
  color: var(--talbot-text);
  border-radius: 14px;
  padding: 18px 20px 14px;
  max-width: 74%;
  min-width: 220px;
}

.talbot-bot-body {
  font-size: 15px;
  line-height: 1.65;
  color: var(--talbot-text);
  word-break: break-word;
}

.talbot-bot-body p {
  margin: 0 0 10px 0;
  unicode-bidi: plaintext;
}

.talbot-bot-body p:last-child {
  margin-bottom: 0;
}

.talbot-bot-body ul,
.talbot-bot-body ol {
  margin: 6px 0 10px 0;
  padding-inline-start: 20px;
}

.talbot-bot-body li {
  margin-bottom: 4px;
  unicode-bidi: plaintext;
}

.talbot-bot-body code {
  background-color: rgba(27, 49, 94, 0.08);
  border-radius: 4px;
  padding: 1px 5px;
  font-size: 0.92em;
  direction: ltr;
  unicode-bidi: isolate;
}

/* 4. Gold Citation Tags & Answer Actions */
.talbot-citations-row {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin-top: 12px;
}

.talbot-citation-tag {
  display: inline-flex;
  align-items: center;
  background-color: var(--talbot-gold);
  color: #1B2430;
  border-radius: 6px;
  padding: 4px 11px;
  font-size: 13px;
  font-weight: 500;
  line-height: 1.3;
  unicode-bidi: isolate;
}

.talbot-answer-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 10px;
}

.talbot-action-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background-color: #F6F8FC;
  border: 1px solid #D3DCE8;
  border-radius: 7px;
  padding: 5px 11px;
  font-size: 12.5px;
  font-weight: 400;
  color: #2D3B4E;
  cursor: pointer;
  transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

.talbot-action-pill:hover {
  background-color: #FFFFFF;
  border-color: var(--talbot-navy);
  color: var(--talbot-navy);
}

.talbot-action-pill.is-copied {
  border-color: #16A34A;
  color: #166534;
  background-color: #F0FDF4;
}

.talbot-feedback-group {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  background-color: #F6F8FC;
  border: 1px solid #D3DCE8;
  border-radius: 7px;
  padding: 3px 10px 3px 8px;
  font-size: 12.5px;
  color: #2D3B4E;
}

.talbot-feedback-label {
  margin-inline-start: 2px;
}

.talbot-thumb-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  padding: 0;
  border: none;
  border-radius: 5px;
  background: transparent;
  color: #4A5B73;
  cursor: pointer;
  transition: background-color 0.15s ease, color 0.15s ease;
}

.talbot-thumb-btn:hover {
  background-color: #E3EAF5;
  color: var(--talbot-navy);
}

.talbot-thumb-btn.is-active {
  background-color: var(--talbot-navy);
  color: #FFFFFF;
}

/* Loading & Error States inside Bot Bubble */
.talbot-loading {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  font-size: 14.5px;
  font-weight: 500;
  color: var(--talbot-navy);
}

.talbot-loading-spinner {
  width: 16px;
  height: 16px;
  border: 2.5px solid #CFD9EB;
  border-top-color: var(--talbot-navy);
  border-radius: 50%;
  flex-shrink: 0;
  animation: talbot-spin 0.85s linear infinite;
}

@keyframes talbot-spin {
  to {
    transform: rotate(360deg);
  }
}

.talbot-error-text {
  background-color: var(--talbot-error-bg);
  border: 1px solid var(--talbot-error-border);
  color: var(--talbot-error-text);
  border-radius: 8px;
  padding: 10px 13px;
  font-size: 14.5px;
  line-height: 1.5;
}

.talbot-status-alert {
  margin: 0 24px 8px;
  background-color: var(--talbot-error-bg);
  border: 1px solid var(--talbot-error-border);
  color: var(--talbot-error-text);
  border-radius: 8px;
  padding: 8px 12px;
  font-size: 13.5px;
  line-height: 1.45;
}

.talbot-sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip: rect(0, 0, 0, 0);
  white-space: nowrap;
  border: 0;
}

/* 5. Composer Area inside Bottom of White Card */
.talbot-composer {
  width: 100% !important;
  border-top: 1px solid #E6ECF4 !important;
  padding: 16px 24px 18px !important;
  background-color: var(--talbot-surface) !important;
  border-left: none !important;
  border-right: none !important;
  border-bottom: none !important;
  border-radius: 0 !important;
  box-shadow: none !important;
  gap: 12px !important;
}

#talbot-question-input {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  margin: 0 !important;
}

#talbot-question-input textarea,
#talbot-question-input input[type="text"] {
  direction: rtl;
  text-align: right;
  unicode-bidi: plaintext;
  font-size: 15px !important;
  line-height: 1.5 !important;
  color: var(--talbot-text) !important;
  background-color: var(--talbot-surface) !important;
  border: 1px solid var(--talbot-border-input) !important;
  border-radius: 10px !important;
  padding: 12px 15px !important;
  min-height: 46px !important;
  resize: none !important;
  box-shadow: none !important;
}

#talbot-question-input textarea::placeholder,
#talbot-question-input input[type="text"]::placeholder {
  color: #7A889B !important;
  opacity: 1 !important;
}

#talbot-question-input textarea:focus,
#talbot-question-input input[type="text"]:focus {
  border-color: var(--talbot-navy) !important;
}

.talbot-actions-row {
  display: flex !important;
  flex-direction: row !important;
  align-items: center !important;
  justify-content: flex-end !important;
  gap: 10px !important;
  padding: 0 !important;
  margin: 0 !important;
  background: transparent !important;
  border: none !important;
}

#talbot-send-btn {
  background-color: var(--talbot-navy) !important;
  border: 1px solid var(--talbot-navy) !important;
  color: #FFFFFF !important;
  font-size: 14.5px !important;
  font-weight: 500 !important;
  border-radius: 8px !important;
  padding: 8px 18px !important;
  min-height: 38px !important;
  height: auto !important;
  width: auto !important;
  flex: 0 0 auto !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 7px !important;
  box-shadow: none !important;
  cursor: pointer;
}

#talbot-send-btn::before {
  content: "";
  width: 15px;
  height: 15px;
  display: inline-block;
  flex-shrink: 0;
  background-color: currentColor;
  -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m22 2-7 20-4-9-9-4Z'/%3E%3Cpath d='M22 2 11 13'/%3E%3C/svg%3E") no-repeat center / contain;
  mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m22 2-7 20-4-9-9-4Z'/%3E%3Cpath d='M22 2 11 13'/%3E%3C/svg%3E") no-repeat center / contain;
}

#talbot-send-btn:hover:not(:disabled) {
  background-color: var(--talbot-navy-hover) !important;
  border-color: var(--talbot-navy-hover) !important;
}

#talbot-clear-btn {
  background-color: var(--talbot-surface) !important;
  border: 1px solid var(--talbot-border-input) !important;
  color: var(--talbot-navy) !important;
  font-size: 14.5px !important;
  font-weight: 500 !important;
  border-radius: 8px !important;
  padding: 8px 16px !important;
  min-height: 38px !important;
  height: auto !important;
  width: auto !important;
  flex: 0 0 auto !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 7px !important;
  box-shadow: none !important;
  cursor: pointer;
}

#talbot-clear-btn::before {
  content: "";
  width: 15px;
  height: 15px;
  display: inline-block;
  flex-shrink: 0;
  background-color: currentColor;
  -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8'/%3E%3Cpath d='M3 3v5h5'/%3E%3Cpath d='M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16'/%3E%3Cpath d='M16 16h5v5'/%3E%3C/svg%3E") no-repeat center / contain;
  mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8'/%3E%3Cpath d='M3 3v5h5'/%3E%3Cpath d='M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16'/%3E%3Cpath d='M16 16h5v5'/%3E%3C/svg%3E") no-repeat center / contain;
}

#talbot-clear-btn:hover:not(:disabled) {
  background-color: var(--talbot-bot-bg) !important;
  border-color: var(--talbot-navy) !important;
}

/* 6. Small Example Chips Below the Card (13px, thin padding) */
.talbot-examples-row {
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: wrap !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 8px !important;
  width: 100% !important;
  padding: 2px 0 0 !important;
  margin: 0 !important;
  background: transparent !important;
  border: none !important;
}

.talbot-example-chip {
  width: auto !important;
  min-width: 0 !important;
  flex: 0 1 auto !important;
  min-height: 0 !important;
  height: auto !important;
  padding: 5px 12px !important;
  font-size: 13px !important;
  font-weight: 400 !important;
  line-height: 1.3 !important;
  color: #2D3B4E !important;
  background-color: var(--talbot-surface) !important;
  border: 1px solid #D5DCE8 !important;
  border-radius: 999px !important;
  box-shadow: 0 1px 2px rgba(27, 49, 94, 0.04) !important;
  white-space: nowrap !important;
  cursor: pointer;
  transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

.talbot-example-chip:hover:not(:disabled) {
  background-color: var(--talbot-bot-bg) !important;
  border-color: var(--talbot-navy) !important;
  color: var(--talbot-navy) !important;
}

/* 7. Bottom Footer Bar */
.talbot-footer-wrap {
  width: 100% !important;
  margin-top: auto !important;
}

.talbot-footer {
  direction: rtl !important;
  width: 100%;
  background-color: #E7ECF5;
  border-top: 1px solid #D8E0EE;
  padding: 12px 20px;
  text-align: center;
  font-size: 13px;
  line-height: 1.5;
  color: #334155;
}

.talbot-footer p {
  margin: 0;
}

.talbot-footer strong {
  color: var(--talbot-navy);
  font-weight: 600;
}

/* Accessible Focus Outlines */
.gradio-container button:focus-visible,
.gradio-container input:focus-visible,
.gradio-container textarea:focus-visible,
.gradio-container a:focus-visible {
  outline: 2.5px solid var(--talbot-navy) !important;
  outline-offset: 2px !important;
}

/* Hide Gradio default footer */
.gradio-container footer.svelte-1rjryqp,
.gradio-container .built-with {
  display: none !important;
}

@media (prefers-reduced-motion: reduce) {
  .talbot-loading-spinner {
    animation: none !important;
  }
}

/* Tablet Wrapping */
@media (max-width: 1120px) {
  .talbot-header {
    padding: 12px 18px;
  }

  .talbot-header-inner {
    flex-wrap: wrap;
    row-gap: 10px;
  }

  .talbot-header-right {
    flex-wrap: wrap;
    gap: 10px 14px;
  }

  .talbot-header-desc {
    padding-inline-start: 0;
  }

  .talbot-main {
    width: 86% !important;
  }
}

/* Phone Responsive Layout: full-width card and wrapped header */
@media (max-width: 700px) {
  .talbot-header {
    padding: 10px 12px;
  }

  .talbot-header-inner {
    flex-wrap: wrap;
    gap: 8px;
  }

  .talbot-header-right {
    flex-wrap: wrap;
    gap: 8px 10px;
    width: 100%;
    min-width: 0;
  }

  .talbot-header-divider {
    height: 28px;
  }

  .talbot-logo-img {
    height: 30px;
  }

  .talbot-brand-title {
    font-size: 19px;
  }

  .talbot-header-desc {
    width: 100%;
    font-size: 12.5px;
    padding-inline-start: 0;
  }

  .talbot-header-left {
    width: 100%;
    min-width: 0;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 6px 10px;
  }

  .talbot-status-pill {
    white-space: normal;
    font-size: 11.5px;
    padding: 4px 10px;
    max-width: 100%;
  }

  .talbot-greeting {
    font-size: 12.5px;
  }

  .talbot-help-popover {
    left: 12px;
    right: 12px;
    width: auto;
  }

  .talbot-main {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    margin: 10px 0 14px !important;
    padding: 0 10px !important;
  }

  .talbot-card {
    border-radius: 14px !important;
    width: 100% !important;
    min-width: 0 !important;
  }

  .talbot-chat-viewport {
    min-height: 280px;
    max-height: 55vh;
    padding: 14px 10px;
    gap: 14px;
  }

  .talbot-msg-row {
    gap: 8px;
  }

  .talbot-avatar-user,
  .talbot-avatar-bot {
    width: 30px;
    height: 30px;
  }

  .talbot-bubble-user,
  .talbot-bubble-bot {
    min-width: 0 !important;
    max-width: calc(100% - 40px) !important;
    padding: 11px 13px;
  }

  .talbot-composer {
    padding: 12px !important;
  }

  .talbot-actions-row {
    justify-content: flex-end !important;
    flex-wrap: wrap !important;
  }

  .talbot-examples-row {
    gap: 6px !important;
  }

  .talbot-examples-row > * {
    max-width: 100% !important;
    min-width: 0 !important;
  }

  .talbot-example-chip {
    white-space: normal !important;
    max-width: 100% !important;
    text-align: center !important;
    font-size: 12.5px !important;
    padding: 5px 10px !important;
  }

  .talbot-footer {
    padding: 10px 12px;
    font-size: 12px;
  }
}
"""

RTL_CSS = APP_CSS


def _load_logo_data_uri() -> str:
    """Read assets/logo.png and return a data URI for reliable rendering."""
    try:
        raw = LOGO_PATH.read_bytes()
    except OSError:
        logger.warning("Logo file not found at %s", LOGO_PATH)
        return ""
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _build_header_html() -> str:
    """Build the white header bar HTML matching design/mockup.jpeg."""
    logo_uri = _load_logo_data_uri()
    logo_img = (
        f'<img class="talbot-logo-img" src="{logo_uri}" alt="לוגו המרכז האקדמי לב">'
        if logo_uri
        else ""
    )
    return f"""
<header class="talbot-header" dir="rtl" role="banner">
  <div class="talbot-header-inner">
    <div class="talbot-header-right">
      <div class="talbot-logo-group">
        {logo_img}
        <div class="talbot-logo-text" aria-label="המרכז האקדמי לב">
          <span>המרכז</span>
          <span>האקדמי</span>
          <span>לב</span>
        </div>
      </div>
      <div class="talbot-header-divider" aria-hidden="true"></div>
      <div class="talbot-brand-block">
        <h1 class="talbot-brand-title"><span dir="ltr" lang="en">Tal-Bot</span></h1>
        <p class="talbot-brand-subtitle">עוזר תקנון לימודים חכם</p>
      </div>
      <p class="talbot-header-desc">
        שאלו בעברית או באנגלית על בחינות, מועדי ב׳, ערעורים, הצטיינות וזכויות סטודנטים
      </p>
    </div>

    <div class="talbot-header-left">
      <div class="talbot-status-pill" aria-label="סטטוס מערכת">
        <span class="talbot-status-dot" aria-hidden="true"></span>
        <span>גרסת <bdi dir="ltr">MVP</bdi> • מחובר לתקנון הלימודים</span>
      </div>
      <div class="talbot-greeting">
        {_GREETING_USER_SVG}
        <span>שלום, סטודנט/ית</span>
      </div>
      <div class="talbot-header-icons">
        <span class="talbot-icon-static" aria-hidden="true">{_BELL_ICON_SVG}</span>
        <button
          type="button"
          id="talbot-help-btn"
          class="talbot-help-btn"
          aria-expanded="false"
          aria-controls="talbot-help-popover"
          aria-label="עזרה והסבר"
          title="עזרה"
        >
          {_HELP_ICON_SVG}
        </button>
      </div>
    </div>
  </div>

  <div
    id="talbot-help-popover"
    class="talbot-help-popover"
    role="dialog"
    aria-label="איך להשתמש ב-Tal-Bot"
    hidden
  >
    <div class="talbot-help-popover-head">
      <h2 class="talbot-help-popover-title">איך להשתמש ב-<bdi dir="ltr">Tal-Bot</bdi>?</h2>
      <button
        type="button"
        id="talbot-help-close"
        class="talbot-help-close"
        aria-label="סגירה"
      >&times;</button>
    </div>
    <p>הקלידו שאלה על תקנון הלימודים בעברית או באנגלית, או בחרו באחת מהשאלות לדוגמה מתחת לכרטיס השיחה.</p>
    <p>כל תשובה מבוססת על סעיפי התקנון ומציגה תגיות לסעיפים המצוטטים.</p>
    <p>זהו כלי עזר לא רשמי — להחלטות חשובות יש לוודא מול מזכירות הסטודנטים או מדור הבחינות.</p>
  </div>
</header>
"""


FOOTER_HTML = """
<footer class="talbot-footer" dir="rtl" role="contentinfo">
  <p>
    <strong>שימו לב:</strong>
    <bdi dir="ltr" lang="en">Tal-Bot</bdi>
    הוא כלי עזר לא רשמי. לפני קבלת החלטות אקדמיות חשובות, יש לוודא את המידע מול מזכירות הסטודנטים או מדור הבחינות במכללה.
  </p>
</footer>
"""


def build_theme() -> gr.themes.Base:
    """Create the Tal-Bot Gradio theme with Rubik font and mockup palette."""
    theme = gr.themes.Base(
        font=[gr.themes.GoogleFont("Rubik", weights=(400, 500, 600, 700)), "sans-serif"],
        font_mono=["ui-monospace", "Consolas", "monospace"],
    )
    return theme.set(
        body_background_fill="#F0F3F9",
        body_background_fill_dark="#F0F3F9",
        body_text_color="#1B2430",
        body_text_color_dark="#1B2430",
        body_text_color_subdued="#52627A",
        body_text_color_subdued_dark="#52627A",
        background_fill_primary="#FFFFFF",
        background_fill_primary_dark="#FFFFFF",
        background_fill_secondary="#F0F3F9",
        background_fill_secondary_dark="#F0F3F9",
        block_background_fill="#FFFFFF",
        block_background_fill_dark="#FFFFFF",
        block_border_color="#DCE3EE",
        block_border_color_dark="#DCE3EE",
        border_color_primary="#DCE3EE",
        border_color_primary_dark="#DCE3EE",
        border_color_accent="#1B315E",
        border_color_accent_dark="#1B315E",
        color_accent="#1B315E",
        color_accent_soft="#EEF2F9",
        color_accent_soft_dark="#EEF2F9",
        input_background_fill="#FFFFFF",
        input_background_fill_dark="#FFFFFF",
        input_border_color="#CBD5E1",
        input_border_color_dark="#CBD5E1",
        input_border_color_focus="#1B315E",
        input_border_color_focus_dark="#1B315E",
        button_primary_background_fill="#1B315E",
        button_primary_background_fill_dark="#1B315E",
        button_primary_background_fill_hover="#132549",
        button_primary_background_fill_hover_dark="#132549",
        button_primary_border_color="#1B315E",
        button_primary_border_color_dark="#1B315E",
        button_primary_text_color="#FFFFFF",
        button_primary_text_color_dark="#FFFFFF",
        button_secondary_background_fill="#FFFFFF",
        button_secondary_background_fill_dark="#FFFFFF",
        button_secondary_background_fill_hover="#EEF2F9",
        button_secondary_background_fill_hover_dark="#EEF2F9",
        button_secondary_border_color="#CBD5E1",
        button_secondary_border_color_dark="#CBD5E1",
        button_secondary_text_color="#1B315E",
        button_secondary_text_color_dark="#1B315E",
    )


def get_question() -> str:
    """Receive and return a regulation question typed by the student."""
    try:
        return input("\nAsk a regulation question (press Enter to exit): ").strip()
    except EOFError:
        return ""


def display_answer(answer: RegulationAnswer) -> None:
    """Display the grounded answer and its cited sections to the student."""
    label = "Cited Section" if len(answer.cited_sections) == 1 else "Cited Sections"
    sections = ", ".join(answer.cited_sections) if answer.cited_sections else "None"
    print(f"\nAnswer: {answer.answer}")
    print(f"{label}: {sections}")


def run_chat(vector_store_path: str) -> None:
    """Run a multi-turn conversation session, maintaining history across turns."""
    print("Tal-Bot - Academic Regulations Assistant")
    history: list[dict[str, str]] = []
    try:
        while True:
            question = get_question()
            if not question:
                print("Goodbye!")
                break
            try:
                answer = answer_question(
                    question,
                    vector_store_path,
                    history=history,
                )
            except AgentError as exc:
                print(f"\nError: {exc}")
                continue
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer.answer})
            display_answer(answer)
    except KeyboardInterrupt:
        print("\nGoodbye!")


def _extract_message_text(content: Any) -> str:
    """Extract plain text from a Gradio chat message content payload."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif hasattr(item, "text") and isinstance(item.text, str):
                parts.append(item.text)
        return "\n".join(part for part in parts if part)
    return ""


def _normalize_history(history: list[Any] | None) -> list[dict[str, str]]:
    """Convert chat history entries to OpenAI-style role/content dicts."""
    normalized: list[dict[str, str]] = []
    if not history:
        return normalized
    for item in history:
        if isinstance(item, dict):
            role = item.get("role")
            text = _extract_message_text(item.get("content"))
            if role in {"user", "assistant"} and text:
                normalized.append({"role": role, "content": text})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            user_msg, bot_msg = item
            if isinstance(user_msg, str) and user_msg:
                normalized.append({"role": "user", "content": user_msg})
            if isinstance(bot_msg, str) and bot_msg:
                normalized.append({"role": "assistant", "content": bot_msg})
    return normalized


def _format_inline_markdown(raw_line: str) -> str:
    """Safely convert inline markdown and isolate section numbers in a single line."""
    escaped = html.escape(raw_line)
    escaped = _INLINE_CODE_RE.sub(r"<code>\1</code>", escaped)
    escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    escaped = _ITALIC_RE.sub(r"<em>\1</em>", escaped)
    escaped = _INLINE_SECTION_RE.sub(
        lambda match: f'<bdi dir="ltr">{match.group(0)}</bdi>',
        escaped,
    )
    return escaped


def _render_safe_markdown(text: str) -> str:
    """Render basic Markdown (paragraphs, line breaks, lists, bold) into safe HTML."""
    lines = text.strip().splitlines()
    blocks: list[str] = []
    paragraph_lines: list[str] = []
    list_items: list[str] = []
    list_tag: str | None = None

    def flush_paragraph() -> None:
        if paragraph_lines:
            joined = "<br>".join(_format_inline_markdown(line) for line in paragraph_lines)
            blocks.append(f"<p>{joined}</p>")
            paragraph_lines.clear()

    def flush_list() -> None:
        nonlocal list_tag
        if list_items and list_tag:
            items_html = "".join(f"<li>{item}</li>" for item in list_items)
            blocks.append(f"<{list_tag}>{items_html}</{list_tag}>")
            list_items.clear()
            list_tag = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            flush_list()
            continue

        bullet_match = re.match(r"^[-*•]\s+(.+)$", stripped)
        ordered_match = re.match(r"^\d+[.)]\s+(.+)$", stripped)
        if bullet_match:
            flush_paragraph()
            if list_tag not in (None, "ul"):
                flush_list()
            list_tag = "ul"
            list_items.append(_format_inline_markdown(bullet_match.group(1)))
        elif ordered_match:
            flush_paragraph()
            if list_tag not in (None, "ol"):
                flush_list()
            list_tag = "ol"
            list_items.append(_format_inline_markdown(ordered_match.group(1)))
        else:
            flush_list()
            paragraph_lines.append(stripped)

    flush_paragraph()
    flush_list()
    return "".join(blocks)


def _format_citation_tag(section: str) -> str:
    """Render a single cited section as a gold #E0AC45 tag.

    Adds a section title only when one is already present in the section data.
    """
    cleaned = section.strip()
    if not cleaned:
        return ""

    match = _SECTION_PREFIX_RE.match(cleaned)
    if match:
        number = html.escape(match.group(1))
        title = match.group(2).strip() if match.group(2) else ""
        if title:
            escaped_title = html.escape(title)
            inner = f'סעיף <bdi dir="ltr">{number}</bdi> – {escaped_title}'
        else:
            inner = f'סעיף <bdi dir="ltr">{number}</bdi>'
        return f'<span class="talbot-citation-tag">[{inner}]</span>'

    bare_match = _BARE_SECTION_NUM_RE.match(cleaned)
    if bare_match:
        number = html.escape(bare_match.group(1))
        return f'<span class="talbot-citation-tag">[סעיף <bdi dir="ltr">{number}</bdi>]</span>'

    escaped = html.escape(cleaned)
    escaped = _INLINE_SECTION_RE.sub(
        lambda m: f'<bdi dir="ltr">{m.group(0)}</bdi>',
        escaped,
    )
    return f'<span class="talbot-citation-tag">[{escaped}]</span>'


def _format_markdown_answer(answer: RegulationAnswer) -> str:
    """Format a grounded RegulationAnswer with gold citation tags as HTML."""
    body_html = _render_safe_markdown(answer.answer)
    tags = [_format_citation_tag(s) for s in answer.cited_sections if s.strip()]
    if not tags:
        return body_html
    return f'{body_html}<div class="talbot-citations-row">{"".join(tags)}</div>'


def _render_chat_html(entries: list[dict[str, Any]]) -> str:
    """Render the full chat conversation HTML inside the centered white card."""
    rows: list[str] = []
    for entry in entries:
        role = entry.get("role")
        if role == "user":
            text = html.escape(str(entry.get("content", "")))
            timestamp = html.escape(str(entry.get("time", "")))
            time_html = (
                f'<div class="talbot-user-time">{timestamp}</div>' if timestamp else ""
            )
            rows.append(
                '<div class="talbot-msg-row talbot-user-row">'
                f'<div class="talbot-avatar-user" aria-hidden="true">{_USER_AVATAR_SVG}</div>'
                '<div class="talbot-bubble-user">'
                f'<p class="talbot-user-text">{text}</p>'
                f"{time_html}"
                "</div>"
                "</div>"
            )
        elif role == "assistant":
            kind = entry.get("kind", "answer")
            if kind == "loading":
                inner = (
                    '<div class="talbot-loading" role="status" aria-live="polite">'
                    '<span class="talbot-loading-spinner" aria-hidden="true"></span>'
                    "<span>מחפש את הסעיפים הרלוונטיים בתקנון...</span>"
                    "</div>"
                )
            elif kind == "error":
                err_text = html.escape(str(entry.get("content", "")))
                inner = f'<div class="talbot-error-text" role="alert">{err_text}</div>'
            else:
                raw_text = str(entry.get("content", ""))
                cited_sections = list(entry.get("cited_sections") or [])
                body_html = _render_safe_markdown(raw_text)
                tags = [_format_citation_tag(s) for s in cited_sections if str(s).strip()]
                citations_html = (
                    f'<div class="talbot-citations-row" aria-label="סעיפים מצוטטים">{"".join(tags)}</div>'
                    if tags
                    else ""
                )
                copy_payload = html.escape(raw_text, quote=True)
                actions_html = (
                    '<div class="talbot-answer-actions">'
                    f'<button type="button" class="talbot-action-pill talbot-copy-btn" data-copy-text="{copy_payload}">'
                    f"{_COPY_ICON_SVG}"
                    '<span class="talbot-copy-label">העתק תשובה</span>'
                    "</button>"
                    '<div class="talbot-feedback-group" role="group" aria-label="משוב חיובי או שלילי">'
                    f'<button type="button" class="talbot-thumb-btn" data-vote="up" aria-label="משוב חיובי" aria-pressed="false">{_THUMB_UP_SVG}</button>'
                    f'<button type="button" class="talbot-thumb-btn" data-vote="down" aria-label="משוב שלילי" aria-pressed="false">{_THUMB_DOWN_SVG}</button>'
                    '<span class="talbot-feedback-label">משוב חיובי/שלילי</span>'
                    "</div>"
                    "</div>"
                )
                inner = f'<div class="talbot-bot-body">{body_html}</div>{citations_html}{actions_html}'

            rows.append(
                '<div class="talbot-msg-row talbot-bot-row">'
                f'<div class="talbot-bubble-bot">{inner}</div>'
                f'<div class="talbot-avatar-bot" aria-hidden="true">{_BOT_AVATAR_SVG}</div>'
                "</div>"
            )

    return (
        '<div id="talbot-chat-viewport" class="talbot-chat-viewport" '
        'role="log" aria-label="שיחה עם Tal-Bot" aria-live="polite">'
        f'{"".join(rows)}'
        "</div>"
    )


def _format_status_notice(message: str = "", *, is_error: bool = False) -> str:
    """Render an accessible status banner or screen-reader live announcement."""
    if not message:
        return ""
    escaped = html.escape(message)
    if is_error:
        return f'<div class="talbot-status-alert" role="alert">{escaped}</div>'
    return f'<div class="talbot-sr-only" role="status" aria-live="polite">{escaped}</div>'


def _validate_question(raw_question: str) -> tuple[str, str | None]:
    """Validate and trim a student's question before sending it to the agent."""
    question = (raw_question or "").strip()
    if not question:
        return "", "אנא כתבו שאלה לפני השליחה."
    if len(question) > MAX_QUESTION_LENGTH:
        return (
            "",
            f"השאלה ארוכה מדי (עד {MAX_QUESTION_LENGTH} תווים). אנא קצרו אותה ונסו שוב.",
        )
    return question, None


def _friendly_error_message(exc: Exception) -> str:
    """Map internal exceptions to safe, friendly Hebrew messages without leaking secrets."""
    if isinstance(exc, MissingAPIKeyError):
        return (
            "השירות אינו זמין כרגע עקב בעיית הגדרות במערכת. "
            "אנא פנו לצוות התמיכה או נסו שוב מאוחר יותר."
        )
    if isinstance(exc, LLMServiceError):
        lowered = str(exc).lower()
        if "timed out" in lowered or "timeout" in lowered:
            return "הבקשה ארכה זמן רב מדי. אנא נסו שוב בעוד מספר רגעים."
        if "rate limit" in lowered or "429" in lowered:
            return "יש כרגע עומס זמני על המערכת. אנא המתינו מספר שניות ונסו שוב."
        if "authentication" in lowered or "non-ascii" in lowered or "401" in lowered:
            return (
                "השירות אינו זמין כרגע עקב בעיית הגדרות במערכת. "
                "אנא פנו לצוות התמיכה או נסו שוב מאוחר יותר."
            )
        if "network" in lowered or "connection" in lowered:
            return "אירעה בעיית תקשורת זמנית עם השירות. אנא נסו שוב בעוד מספר רגעים."
        return "מצטערים, אירעה תקלה זמנית בקבלת תשובה מהמערכת. אנא נסו שוב בעוד מספר רגעים."
    if isinstance(exc, AgentError):
        return "מצטערים, לא הצלחנו להשלים את הבדיקה בתקנון כרגע. אנא נסו שוב בעוד רגע."
    return "מצטערים, אירעה שגיאה בלתי צפויה. אנא נסו שוב בעוד מספר רגעים."


def create_web_ui(vector_store_path: str) -> gr.Blocks:
    """Build and return the Gradio Blocks application matching design/mockup.jpeg."""

    def handle_question(
        raw_question: str,
        ui_messages: list[dict[str, Any]] | None,
        agent_history: list[dict[str, str]] | None,
    ) -> Iterator[
        tuple[str, list[dict[str, Any]], list[dict[str, str]], str, str]
    ]:
        entries = list(ui_messages or [])
        clean_history = _normalize_history(agent_history)[-MAX_HISTORY_MESSAGES:]

        question, validation_error = _validate_question(raw_question)
        if validation_error is not None:
            yield (
                _render_chat_html(entries),
                entries,
                clean_history,
                raw_question,
                _format_status_notice(validation_error, is_error=True),
            )
            return

        sent_time = datetime.now().strftime("%H:%M")
        user_entry = {"role": "user", "content": question, "time": sent_time}
        pending_entries = entries + [
            user_entry,
            {"role": "assistant", "kind": "loading", "content": ""},
        ]
        yield (
            _render_chat_html(pending_entries),
            entries,
            clean_history,
            "",
            _format_status_notice("מחפש את הסעיפים הרלוונטיים בתקנון..."),
        )

        try:
            answer = answer_question(
                question,
                vector_store_path,
                history=clean_history,
            )
        except Exception as exc:
            logger.warning("Tal-Bot request failed with %s", type(exc).__name__)
            friendly_msg = _friendly_error_message(exc)
            error_entries = entries + [
                user_entry,
                {"role": "assistant", "kind": "error", "content": friendly_msg},
            ]
            yield (
                _render_chat_html(error_entries),
                error_entries,
                clean_history,
                "",
                _format_status_notice(friendly_msg, is_error=False),
            )
            return

        updated_history = (
            clean_history
            + [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer.answer},
            ]
        )[-MAX_HISTORY_MESSAGES:]
        completed_entries = entries + [
            user_entry,
            {
                "role": "assistant",
                "kind": "answer",
                "content": answer.answer,
                "cited_sections": list(answer.cited_sections),
            },
        ]
        yield (
            _render_chat_html(completed_entries),
            completed_entries,
            updated_history,
            "",
            _format_status_notice("התשובה מוכנה."),
        )

    def clear_conversation() -> tuple[
        str, list[dict[str, Any]], list[dict[str, str]], str, str
    ]:
        return _render_chat_html([]), [], [], "", _format_status_notice("השיחה נוקתה.")

    with gr.Blocks(
        title="Tal-Bot — עוזר תקנון לימודים חכם",
        fill_width=True,
        fill_height=True,
        analytics_enabled=False,
    ) as app:
        ui_messages_state = gr.State([])
        agent_history_state = gr.State([])

        gr.HTML(_build_header_html(), elem_classes=["talbot-bare"])

        with gr.Column(elem_classes=["talbot-main"]):
            with gr.Column(elem_classes=["talbot-card"]):
                chat_html = gr.HTML(
                    value=_render_chat_html([]),
                    elem_id="talbot-chat-host",
                    elem_classes=["talbot-bare"],
                )

                status_notice = gr.HTML(
                    value="",
                    elem_id="talbot-status-notice",
                    elem_classes=["talbot-bare"],
                )

                with gr.Column(elem_classes=["talbot-composer"]):
                    question_input = gr.Textbox(
                        label="השאלה שלך על תקנון הלימודים",
                        show_label=False,
                        placeholder="הקלידו שאלה כאן... (לדוגמה: איחרתי ב-20 דקות למבחן, מותר לי להיכנס?)",
                        lines=1,
                        max_lines=1,
                        max_length=MAX_QUESTION_LENGTH,
                        rtl=True,
                        autofocus=False,
                        container=False,
                        elem_id="talbot-question-input",
                    )
                    with gr.Row(elem_classes=["talbot-actions-row"]):
                        clear_btn = gr.Button(
                            "שיחה חדשה",
                            variant="secondary",
                            scale=0,
                            min_width=0,
                            elem_id="talbot-clear-btn",
                        )
                        send_btn = gr.Button(
                            "שליחה",
                            variant="primary",
                            scale=0,
                            min_width=0,
                            elem_id="talbot-send-btn",
                        )

            with gr.Row(elem_classes=["talbot-examples-row"]):
                example_buttons = [
                    gr.Button(
                        question,
                        variant="secondary",
                        scale=0,
                        min_width=0,
                        elem_classes=["talbot-example-chip"],
                        elem_id=f"talbot-example-{idx}",
                    )
                    for idx, question in enumerate(EXAMPLE_QUESTIONS, start=1)
                ]

        gr.HTML(FOOTER_HTML, elem_classes=["talbot-bare", "talbot-footer-wrap"])

        chat_outputs = [
            chat_html,
            ui_messages_state,
            agent_history_state,
            question_input,
            status_notice,
        ]

        question_input.submit(
            fn=handle_question,
            inputs=[question_input, ui_messages_state, agent_history_state],
            outputs=chat_outputs,
            show_progress="hidden",
            concurrency_limit=DEFAULT_CONCURRENCY_LIMIT,
            api_visibility="private",
        )
        send_btn.click(
            fn=handle_question,
            inputs=[question_input, ui_messages_state, agent_history_state],
            outputs=chat_outputs,
            show_progress="hidden",
            concurrency_limit=DEFAULT_CONCURRENCY_LIMIT,
            api_visibility="private",
        )
        clear_btn.click(
            fn=clear_conversation,
            inputs=[],
            outputs=chat_outputs,
            show_progress="hidden",
            api_visibility="private",
        )

        def _make_example_handler(example_question: str):
            def _handle_example(
                ui_messages: list[dict[str, Any]] | None,
                agent_history: list[dict[str, str]] | None,
            ) -> Iterator[
                tuple[str, list[dict[str, Any]], list[dict[str, str]], str, str]
            ]:
                yield from handle_question(
                    example_question,
                    ui_messages,
                    agent_history,
                )

            return _handle_example

        for idx, example_text in enumerate(EXAMPLE_QUESTIONS):
            example_buttons[idx].click(
                fn=_make_example_handler(example_text),
                inputs=[ui_messages_state, agent_history_state],
                outputs=chat_outputs,
                show_progress="hidden",
                concurrency_limit=DEFAULT_CONCURRENCY_LIMIT,
                api_visibility="private",
            )

    app.queue(
        default_concurrency_limit=DEFAULT_CONCURRENCY_LIMIT,
        max_size=MAX_QUEUE_SIZE,
    )
    return app


def launch_web_ui(vector_store_path: str) -> None:
    """Launch the Gradio web chat interface for Tal-Bot."""
    app = create_web_ui(vector_store_path)
    app.launch(
        theme=build_theme(),
        css=APP_CSS,
        head=HEAD_HTML,
        js=APP_JS,
        show_error=False,
        footer_links=[],
    )
