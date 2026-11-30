import io

import httpx
import pytest
from PIL import Image

from app import aliyun_images
from app.generated_views import ImageGenerationError


def install_transport(monkeypatch, handler):
    client = httpx.Client
    monkeypatch.setattr(aliyun_images.httpx, "Client", lambda **kw: client(
        transport=httpx.MockTransport(handler), **kw))


def test_sheet_is_saved_as_four_views_without_sending_key_to_download(tmp_path, monkeypatch):
    sheet = Image.new("RGB", (1536, 1024))
    for box, color in zip([(0, 0, 768, 512), (768, 0, 1536, 512),
                           (0, 512, 768, 1024), (768, 512, 1536, 1024)],
                          ["red", "green", "blue", "yellow"]):
        sheet.paste(color, box)
    buffer = io.BytesIO()
    sheet.save(buffer, "PNG")
    calls = []

    def handler(request):
        calls.append(request.method)
        if request.method == "POST":
            assert request.headers["authorization"] == "Bearer test-key"
            return httpx.Response(200, json={"output": {"choices": [{"message": {
                "content": [{"image": "https://image.example/signed.png"}]}}]}})
        assert "authorization" not in request.headers
        return httpx.Response(200, content=buffer.getvalue())

    install_transport(monkeypatch, handler)
    batch = aliyun_images.create_aliyun_views("lantern", tmp_path, "test-key", "qwen-image-2.1-turbo")
    assert calls == ["POST", "GET"]
    for angle in ("front", "right", "back", "left"):
        with Image.open(tmp_path / batch.hex / f"{angle}.png") as image:
            assert image.size == (768, 512)


@pytest.mark.parametrize("status,code", [(401, "InvalidApiKey"), (429, "Throttling"), (500, "InternalError")])
def test_upstream_errors_preserved_without_response_body(tmp_path, monkeypatch, status, code):
    install_transport(monkeypatch, lambda request: httpx.Response(status, json={
        "code": code, "message": "secret upstream body"}))
    with pytest.raises(ImageGenerationError) as caught:
        aliyun_images.create_aliyun_views("lantern", tmp_path, "test-key", "test-model")
    assert str(status) in str(caught.value)
    assert code in str(caught.value)
    assert "secret" not in str(caught.value)
    assert not list(tmp_path.iterdir())


def test_invalid_image_does_not_publish_partial_batch(tmp_path, monkeypatch):
    def handler(request):
        if request.method == "POST":
            return httpx.Response(200, json={"output": {"choices": [{"message": {
                "content": [{"image": "https://image.example/broken.png"}]}}]}})
        return httpx.Response(200, content=b"not an image")
    install_transport(monkeypatch, handler)
    with pytest.raises(ImageGenerationError):
        aliyun_images.create_aliyun_views("lantern", tmp_path, "test-key", "test-model")
    assert not list(tmp_path.iterdir())


def test_aliyun_failure_never_falls_back_to_remote_gpu(monkeypatch):
    from app import main
    monkeypatch.setenv("SF_IMAGE_PROVIDER", "aliyun")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("SF_REMOTE_PASSWORD", "test-password")
    def failed(*args, **kwargs):
        raise ImageGenerationError("aliyun failure")
    def forbidden(*args, **kwargs):
        pytest.fail("Aliyun must not fall back to the unavailable B server")
    monkeypatch.setattr(main, "create_views", failed)
    monkeypatch.setattr(main, "ssh_views", forbidden)
    with pytest.raises(main.HTTPException) as caught:
        main.generate_views(main.GeneratedViewsRequest(prompt="lantern"))
    assert caught.value.status_code == 502
    assert caught.value.detail == "aliyun failure"
