# Reference image to 24 views

The GenerateModel page uploads one reference image to `POST /api/seva-view-jobs`
as multipart field `file`. The response is HTTP 202 with a persistent job.
Poll `GET /api/jobs/{id}`; on completion read `GET /api/seva-views/{id}`.
The result contains exactly 24 frames, including the reference camera, from
23 SEVA target cameras along the existing 120-degree orbit. It is not a full
360-degree reconstruction guarantee. Reconstruction is a separate user action.

Generation is restricted to A (`ip.fz8.suanlix.cn:17348`) at both admission
and execution. The worker uses the locally installed SEVA weights on A via SSH.
There is no cloud-provider selection or fallback in this path. Offline or
unready workers yield HTTP 503. Invalid images yield 422, oversized images 413.
Input limits: 25 MiB, minimum side 256 pixels, maximum 24 megapixels.

Run `python -m unittest discover -s tests -p test_reference_views.py -v`
and `npm run typecheck` / `npm run build` in frontend for local checks.
Real GPU generation still requires a reachable A server and an uploaded image.
