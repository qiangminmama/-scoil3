"""SSH transport backed by paramiko (credential from the runner environment).

The previous implementation shelled out to plink/pscp, which opens a new SSH
connection for every operation. On a lossy link that is unusable: jobs died
half-way through with 'SSH operation unavailable or timed out'. This version
keeps one transport per Remote instance, reconnects with backoff, and retries
each operation a few times.
"""

import os
import shlex
import time
from pathlib import Path

import paramiko


class RemoteError(RuntimeError):
    pass


class Remote:
    def __init__(self):
        self.host = os.environ.get("SF_REMOTE_HOST", "ip.fz8.suanlix.cn")
        self.port = int(os.environ.get("SF_REMOTE_PORT", "17348"))
        self.user = os.environ.get("SF_REMOTE_USER", "root")
        self.password = os.environ.get("SF_REMOTE_PASSWORD", "")
        if not self.password:
            raise RemoteError("SF_REMOTE_PASSWORD is required")
        self._transport: paramiko.Transport | None = None
        self.capabilities: dict[str, bool] = {}

    # ---------------- connection handling ----------------
    def _connect(self, attempts: int = 8, connect_timeout: float = 20,
                 banner_timeout: float = 45) -> paramiko.Transport:
        last = None
        for attempt in range(1, attempts + 1):
            try:
                sock_kwargs = (self.host, self.port)
                import socket as _socket

                sock = _socket.create_connection(sock_kwargs, timeout=connect_timeout)
                sock.settimeout(120)
                transport = paramiko.Transport(sock)
                transport.banner_timeout = banner_timeout
                transport.auth_timeout = banner_timeout
                transport.connect(username=self.user, password=self.password)
                return transport
            except Exception as exc:                     # noqa: BLE001 - transient link errors
                last = exc
                time.sleep(min(12, 2 * attempt))
        raise RemoteError(f"SSH connect failed after {attempts} attempts: {last}")

    def check_available(self, timeout: float = 15) -> None:
        """Authenticate to the configured host before the runner claims jobs."""
        try:
            if self._transport is None or not self._transport.is_active():
                self._drop()
                self._transport = self._connect(
                    attempts=1, connect_timeout=timeout, banner_timeout=max(timeout, 45)
                )
            self.command("true", timeout=timeout, attempts=1)
            # Advertise SEVA only when A has the actual runtime, weights and CUDA tools.
            # The job folder gets the SEVA launcher from this checkout. Its generated
            # run directory and model weights are provisioned separately on host A.
            probe = """test -x /opt/wm/venv/bin/python && test -d /opt/wm/src/stable-virtual-camera && test -f /opt/wm/weights/seva/modelv1.1.safetensors && test -f /opt/wm/weights/seva/clip/open_clip_model.safetensors && test -f /opt/wm/weights/seva/sd21-vae/vae/diffusion_pytorch_model.safetensors && test -x /opt/colmap-cuda/bin/colmap && test -x /opt/mvs-cuda/build/bin/TextureMesh && echo seva-ready || echo seva-unavailable"""
            self.capabilities["seva"] = self.command(probe, timeout=timeout, attempts=1).strip() == "seva-ready"
            tools = """test -x /opt/colmap-cuda/bin/colmap && test -x /opt/mvs-cuda/build/bin/TextureMesh && echo mvs-ready || echo mvs-unavailable"""
            self.capabilities["mvs"] = self.command(tools, timeout=timeout, attempts=1).strip() == "mvs-ready"
        except Exception:
            try:
                self._drop()
            except Exception:
                pass
            raise

    def _ensure(self) -> paramiko.Transport:
        if self._transport is not None and self._transport.is_active():
            return self._transport
        self._transport = self._connect()
        return self._transport

    def _drop(self) -> None:
        if self._transport is not None:
            try:
                self._transport.close()
            except Exception:                            # noqa: BLE001
                pass
            self._transport = None

    def close(self) -> None:
        self._drop()

    # ---------------- operations ----------------
    def command(self, command, timeout=60, attempts: int = 4):
        last = None
        for _ in range(attempts):
            try:
                transport = self._ensure()
                channel = transport.open_session()
                channel.settimeout(timeout)
                channel.exec_command(command)
                out = b""
                while True:
                    chunk = channel.recv(65536)
                    if not chunk:
                        break
                    out += chunk
                status = channel.recv_exit_status()
                channel.close()
                text = out.decode("utf-8", "replace")
                if status != 0:
                    raise RemoteError(f"remote command exited {status}: {text[-800:]}")
                return text
            except RemoteError:
                raise
            except Exception as exc:                     # noqa: BLE001
                last = exc
                self._drop()
                time.sleep(2)
        raise RemoteError(f"SSH command failed: {last}")

    def upload(self, local, remote, attempts: int = 4):
        last = None
        for _ in range(attempts):
            try:
                transport = self._ensure()
                sftp = paramiko.SFTPClient.from_transport(transport)
                try:
                    sftp.put(str(local), str(remote))
                finally:
                    sftp.close()
                return
            except Exception as exc:                     # noqa: BLE001
                last = exc
                self._drop()
                time.sleep(2)
        raise RemoteError(f"SSH upload failed: {last}")

    def download(self, remote, local, attempts: int = 4):
        temp = Path(str(local) + ".partial")
        last = None
        for _ in range(attempts):
            try:
                transport = self._ensure()
                sftp = paramiko.SFTPClient.from_transport(transport)
                try:
                    sftp.get(str(remote), str(temp))
                finally:
                    sftp.close()
                temp.replace(local)
                return
            except Exception as exc:                     # noqa: BLE001
                last = exc
                if temp.exists():
                    temp.unlink(missing_ok=True)
                self._drop()
                time.sleep(2)
        raise RemoteError(f"SSH download failed: {last}")

    def file_size(self, remote):
        output = self.command(f"stat -c %s -- {shlex.quote(str(remote))}")
        try:
            return int(output.strip())
        except ValueError:
            raise RemoteError("Remote file size is unavailable") from None

    def stream(self, remote, chunk_size: int = 1 << 20):
        transport = self._ensure()
        sftp = paramiko.SFTPClient.from_transport(transport)
        try:
            with sftp.open(str(remote), "rb") as handle:
                while True:
                    chunk = handle.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk
        finally:
            sftp.close()
