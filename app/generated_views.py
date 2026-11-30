"""Create four related image views before sending them to reconstruction."""
import base64
import hashlib
import io
import json
import os
import time
import ssl
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx
from PIL import Image, ImageOps

SIZE = "1536x1024"
ANGLES = (
    ("front", "front three-quarter view, showing the subject and its surroundings"),
    ("right", "move the camera around the same subject to its right side, about 70 degrees from the front"),
    ("back", "move the camera around the same subject to its rear-right, about 145 degrees from the front"),
    ("left", "move the camera around the same subject to its left side, about 70 degrees from the front on the other side"),
)


class ImageGenerationError(RuntimeError):
    pass


@dataclass(frozen=True)
class GatewayConfig:
    base_url: str
    token: str
    tls: ssl.SSLContext

    @classmethod
    def load(cls, path: Path):
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        url = urlsplit(config["gatewayUrl"])
        token = config["token"]
        if (url.scheme != "https" or not url.hostname or url.username is not None
                or url.query or url.fragment or not isinstance(token, str) or not token.strip()):
            raise ValueError("Invalid gateway URL or token")
        ca_file = path.with_name("gateway-ca.crt")
        return cls(config["gatewayUrl"].rstrip("/") + "/v1/", token.strip(),
                   ssl.create_default_context(cafile=str(ca_file)))


def contact_sheet_prompt(subject: str) -> str:
    return (
        f"Create a four-camera reference sheet for this exact static 3D scene: {subject}. "
        "Single edge-to-edge 2 by 2 grid of four equal 3:2 landscape photographs. "
        "The vertical and horizontal splits are exactly at the image midpoint. "
        "Top left: front three-quarter. Top right: right side. "
        "Bottom left: rear three-quarter. Bottom right: left side. "
        "Show the exact same subject, surroundings, scale and lighting from distinct camera locations. "
        "Use real parallax and overlap between adjacent directions. "
        "No caption, border, gap, text or montage inside a quadrant."
    )


def split_gateway_views(client: httpx.Client, subject: str) -> list[bytes]:
    prompt = contact_sheet_prompt(subject)
    response = client.post("images/generations", json={"prompt": prompt, "n": 1, "size": SIZE})
    response.raise_for_status()
    raw, _ = normalize_image(response.json()["data"][0]["b64_json"])
    return split_contact_sheet(raw)


def split_contact_sheet(raw: bytes) -> list[bytes]:
    with Image.open(io.BytesIO(raw)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = image.size
        if min(width, height) < 1024 or width % 2 or height % 2 or width * height > 24_000_000:
            raise ImageGenerationError("图集需能裁为四张至少 512 × 512 像素的等大视图。")
        half_width, half_height = width // 2, height // 2
        views = []
        for col, row in ((0, 0), (1, 0), (0, 1), (1, 1)):
            output = io.BytesIO()
            image.crop((col * half_width, row * half_height,
                        (col + 1) * half_width, (row + 1) * half_height)).save(output, "PNG")
            views.append(output.getvalue())
    return views


def openai_image(client: httpx.Client, model: str, prompt: str, anchor: bytes | None) -> str:
    request = {"model": model, "size": SIZE, "quality": "medium", "output_format": "png",
               "prompt": prompt}
    if anchor is None:
        response = client.post("images/generations", json=request)
    else:
        response = client.post("images/edits", data=request,
                               files=[("image[]", ("anchor.png", anchor, "image/png"))])
    response.raise_for_status()
    return response.json()["data"][0]["b64_json"]


def gemini_image(client: httpx.Client, model: str, prompt: str, anchor: bytes | None) -> str:
    parts = [{"text": prompt}]
    if anchor is not None:
        parts.append({"inlineData": {"mimeType": "image/png",
                                     "data": base64.b64encode(anchor).decode("ascii")}})
    response = client.post(f"models/{model}:generateContent", json={
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": "3:2"}},
    })
    response.raise_for_status()
    for candidate in response.json().get("candidates", []):
        for part in candidate.get("content", {}).get("parts", []):
            media = part.get("inlineData", {})
            if not part.get("thought") and media.get("mimeType", "").startswith("image/"):
                return media["data"]
    raise ImageGenerationError("Gemini 没有返回最终图像，请检查模型配置或修改提示词。")


def normalize_image(encoded: str) -> tuple[bytes, tuple[int, int]]:
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) > 25 * 1024**2:
        raise ValueError("Image too large")
    with Image.open(io.BytesIO(raw)) as image:
        size = image.size
        if min(size) < 512 or size[0] * size[1] > 24_000_000:
            raise ValueError("Unexpected image dimensions")
        if image.format == "PNG":
            image.verify()
            return raw, size
        image.load()
        output = io.BytesIO()
        image.convert("RGB").save(output, "PNG")
    if output.tell() > 25 * 1024**2:
        raise ValueError("Normalized image too large")
    return output.getvalue(), size


def create_views(prompt: str, root: Path, key: str, model: str, *, provider: str = "openai", gateway: GatewayConfig | None = None, batch: UUID | None = None) -> UUID:
    scene = (
        f"Subject and scene: {prompt}\n"
        "One photographic camera frame of a coherent static physical scene. "
        "Keep the main subject fully in frame with overlap around it. Use stable diffuse "
        "lighting and the same focal length and scale. No montage, labels, or text."
    )
    if gateway is not None:
        base_url = gateway.base_url
        headers = {"x-api-key": gateway.token}
    elif provider == "gemini":
        base_url = "https://generativelanguage.googleapis.com/v1beta/"
        headers = {"x-goog-api-key": key}
        request_image = gemini_image
    else:
        base_url = "https://api.openai.com/v1/"
        headers = {"Authorization": f"Bearer {key}"}
        request_image = openai_image
    try:
        with httpx.Client(base_url=base_url, headers=headers,
                          timeout=httpx.Timeout(240, connect=10),
                          verify=gateway.tls if gateway else True,
                          trust_env=gateway is None) as client:
            if gateway is not None:
                views = split_gateway_views(client, prompt)
            else:
                def fetch(angle: str, anchor: bytes | None = None) -> tuple[bytes, tuple[int, int]]:
                    prompt = f"{scene}\nCamera: {angle}."
                    if anchor is not None:
                        prompt += (
                            " Use the reference as the same scene at a different physical camera position. "
                            "Preserve its objects, proportions, marks, layout, lighting, and materials. "
                            "Change viewpoint with parallax, including only newly visible surfaces."
                        )
                    return normalize_image(request_image(client, model, prompt, anchor))

                anchor, size = fetch(ANGLES[0][1])
                with ThreadPoolExecutor(max_workers=3) as executor:
                    edits = list(executor.map(lambda view: fetch(view[1], anchor), ANGLES[1:]))
                if any(edit_size != size for _, edit_size in edits):
                    raise ImageGenerationError("四张生成图的尺寸不一致，请重新生成。")
                views = [anchor, *(image for image, _ in edits)]
    except httpx.HTTPStatusError as exc:
        raise ImageGenerationError(f"图像服务返回 HTTP {exc.response.status_code}。") from None
    except httpx.RequestError:
        raise ImageGenerationError("无法连接图像服务，请检查当前网络和 VPN。") from None
    except (KeyError, IndexError, OSError, TypeError, ValueError, Image.DecompressionBombError):
        raise ImageGenerationError("图像生成失败，未获得四张完整的 PNG。") from None

    return save_views(root, views, batch=batch)


def parallax_report(views: list[bytes], size: int = 256) -> dict:
    """Measure how much the frames actually differ.

    Photogrammetry needs real camera motion. Diffusion edits often return
    near-identical frames, which COLMAP cannot triangulate; this report lets
    the API reject them before a doomed job enters the queue.
    """
    import itertools

    import numpy as np

    frames = []
    for raw in views:
        with Image.open(io.BytesIO(raw)) as image:
            frames.append(np.asarray(image.convert("L").resize((size, size)), dtype=np.float32))
    pairs = []
    for a, b in itertools.combinations(range(len(frames)), 2):
        diff = np.abs(frames[a] - frames[b])
        pairs.append({
            "a": a,
            "b": b,
            "meanAbsDiff": round(float(diff.mean()), 2),
            "changedPercent": round(float((diff > 10).mean() * 100), 1),
        })
    return {
        "pairs": pairs,
        "maxMeanAbsDiff": max(p["meanAbsDiff"] for p in pairs),
        "maxChangedPercent": max(p["changedPercent"] for p in pairs),
    }


def save_views(root: Path, views: list[bytes], batch: UUID | None = None) -> UUID:
    if len(views) != len(ANGLES) or len({hashlib.sha256(view).digest() for view in views}) != len(ANGLES):
        raise ImageGenerationError("图像服务返回了重复视图，请重新生成。")
    batch = batch or uuid4()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as staging:
        folder = Path(staging) / batch.hex
        folder.mkdir()
        for (label, _), image in zip(ANGLES, views):
            (folder / f"{label}.png").write_bytes(image)
        folder.rename(root / batch.hex)
    return batch

def gateway_reachable(config: GatewayConfig, timeout: float = 6.0) -> bool:
    """True when the gateway host accepts a TCP connection."""
    import socket as _socket
    from urllib.parse import urlsplit

    url = urlsplit(config.base_url)
    host = url.hostname
    port = url.port or (443 if url.scheme == "https" else 80)
    if not host:
        return False
    try:
        with _socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ssh_views(prompt: str, root: Path, batch: UUID) -> list[tuple[str, tuple[int, int]]]:
    """Render the four views on our own GPU host with SDXL-Turbo (no external gateway)."""
    import shlex
    import socket as _socket

    import paramiko

    host = os.environ.get("SF_REMOTE_HOST", "ip.fz8.suanlix.cn")
    port = int(os.environ.get("SF_REMOTE_PORT", "17348"))
    user = os.environ.get("SF_REMOTE_USER", "root")
    password = os.environ.get("SF_REMOTE_PASSWORD", "")
    if not password:
        raise ImageGenerationError("远程 GPU 未配置 SF_REMOTE_PASSWORD，无法自托管生成视图。")

    script = Path(__file__).resolve().parent.parent / "tools" / "gen_views_sdxl.py"
    remote_dir = f"/opt/wm/out/genviews/{batch.hex}"
    remote_script = "/root/gen_views_sdxl.py"
    out_dir = root / batch.hex
    out_dir.mkdir(parents=True, exist_ok=True)

    last_error = "unknown"
    for _attempt in range(1, 7):
        transport = None
        try:
            sock = _socket.create_connection((host, port), timeout=25)
            sock.settimeout(900)
            transport = paramiko.Transport(sock)
            transport.banner_timeout = 45
            transport.auth_timeout = 45
            transport.connect(username=user, password=password)
            sftp = paramiko.SFTPClient.from_transport(transport)
            sftp.put(str(script), remote_script)
            sftp.close()

            command = (
                ". /opt/wm/venv/bin/activate && "
                f"mkdir -p {remote_dir} && "
                f"python {remote_script} --prompt {shlex.quote(prompt)} "
                f"--outdir {remote_dir} --size 1024 2>&1 | tail -3"
            )
            channel = transport.open_session()
            channel.settimeout(900)
            channel.exec_command(command)
            output = b""
            while True:
                chunk = channel.recv(65536)
                if not chunk:
                    break
                output += chunk
            channel.close()
            text = output.decode("utf-8", "replace")
            if "GEN_VIEWS_DONE" not in text:
                raise ImageGenerationError(f"远程生成失败：{text[-400:]}")

            sftp = paramiko.SFTPClient.from_transport(transport)
            results: list[tuple[str, tuple[int, int]]] = []
            for angle, _ in ANGLES:
                remote = f"{remote_dir}/{angle}.png"
                local = out_dir / f"{angle}.png"
                sftp.get(remote, str(local))
                with Image.open(local) as img:
                    results.append((angle, img.size))
            sftp.close()
            return results
        except ImageGenerationError:
            raise
        except Exception as exc:                     # transient SSH failures are common here
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(2)
        finally:
            if transport is not None:
                transport.close()
    raise ImageGenerationError(f"远程生成连接失败：{last_error}")

