"""Telegram alerts for admins and inspectors (optional).

Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to enable. Without them, messages
are only logged. Sends are capped per hour so one ongoing case cannot flood
the channel.
"""
from __future__ import annotations

import logging
import os
import time
import urllib.parse
import urllib.request

log = logging.getLogger("ptd.notify")


class Notifier:
    def __init__(self, max_per_hour: int = 20):
        self.token = os.environ.get("TELEGRAM_BOT_TOKEN")
        self.chat = os.environ.get("TELEGRAM_CHAT_ID")
        self.max_per_hour = max_per_hour
        self.sent: list[float] = []

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat)

    def send(self, text: str) -> bool:
        now = time.time()
        self.sent = [t for t in self.sent if now - t < 3600]
        if len(self.sent) >= self.max_per_hour:
            log.info("telegram rate limit reached, skipped: %s", text[:60])
            return False
        if not self.enabled:
            log.info("telegram (disabled): %s", text[:80])
            return False
        data = urllib.parse.urlencode({"chat_id": self.chat, "text": text}).encode()
        try:
            urllib.request.urlopen(f"https://api.telegram.org/bot{self.token}/sendMessage", data=data, timeout=10)
            self.sent.append(now)
            return True
        except Exception as e:  # network problems must never stop the replay
            log.warning("telegram send failed: %s", e)
            return False
