"""Outgoing transactional email over SMTP.

Configure with:
    SF_SMTP_HOST  smtp.example.com
    SF_SMTP_PORT  465 (ssl) or 587 (starttls)
    SF_SMTP_USER  login (optional for relay-only setups)
    SF_SMTP_PASS  password or app password
    SF_SMTP_FROM  "Scoil3 <no-reply@example.com>"
    SF_SMTP_TLS   auto | ssl | starttls | none   (default auto)

When the host or sender is missing, email is disabled and callers must fall
back to a non-email path (the UI then says verification is unavailable).
"""

from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formataddr, parseaddr

TIMEOUT = 20


class MailError(RuntimeError):
    pass


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def configured() -> bool:
    return bool(_env("SF_SMTP_HOST") and _env("SF_SMTP_FROM"))


def _mode() -> str:
    mode = _env("SF_SMTP_TLS", "auto").lower()
    if mode in {"ssl", "starttls", "none"}:
        return mode
    return "ssl" if _port() == 465 else "starttls"


def _port() -> int:
    try:
        return int(_env("SF_SMTP_PORT", "465"))
    except ValueError:
        return 465


def send(to: str, subject: str, text: str, html: str | None = None) -> None:
    if not configured():
        raise MailError("邮件服务未配置（SF_SMTP_HOST / SF_SMTP_FROM）。")
    sender = _env("SF_SMTP_FROM")
    name, address = parseaddr(sender)
    message = EmailMessage()
    message["From"] = formataddr((name or "Scoil3", address))
    message["To"] = to
    message["Subject"] = subject
    message.set_content(text)
    if html:
        message.add_alternative(html, subtype="html")

    mode = _mode()
    host, port = _env("SF_SMTP_HOST"), _port()
    user, password = _env("SF_SMTP_USER"), _env("SF_SMTP_PASS")
    try:
        if mode == "ssl":
            client = smtplib.SMTP_SSL(host, port, timeout=TIMEOUT,
                                      context=ssl.create_default_context())
        else:
            client = smtplib.SMTP(host, port, timeout=TIMEOUT)
        with client:
            client.ehlo()
            if mode == "starttls":
                client.starttls(context=ssl.create_default_context())
                client.ehlo()
            if user:
                client.login(user, password)
            client.send_message(message)
    except (OSError, smtplib.SMTPException) as exc:
        raise MailError(f"发送邮件失败：{type(exc).__name__}") from None
