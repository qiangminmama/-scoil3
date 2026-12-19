export type JobStatus =
  | "queued"
  | "running"
  | "completed"
  | "failed"
  | "canceled";

export interface GeometryReport {
  triangles?: number;
  vertices?: number;
  uvTriangles?: number;
  textureCount?: number;
  embeddedTextures?: number;
  degenerateTriangles?: number;
  issues?: string[];
  fileBytes?: number;
}

export interface ComponentReport {
  componentCountBefore?: number;
  componentCountAfter?: number;
  facesBefore?: number;
  facesAfter?: number;
  removedFaces?: number;
  primaryFaceRatio?: number;
  rule?: string;
}

export interface JobResult {
  backend?: string;
  registered_views?: number;
  input_views?: number;
  faces?: number;
  texture?: number;
  schemaVersion?: number;
  qualityTier?: string;
  qualityStatus?: string;
  model?: string;
  mesh?: string;
  inputImages?: number | null;
  scaleCalibrated?: boolean;
  ueValidated?: boolean;
  status?: string;
  elapsedSeconds?: number;
  config?: {
    profile?: string;
    inputImages?: number;
    singleCamera?: number;
    strictSfm?: number;
  };
  warnings?: string[];
  geometryReport?: GeometryReport;
  componentReport?: ComponentReport;
  pixal?: PixalReport;
  projection?: {
    accepted?: boolean;
    iou?: number;
    mae_original?: number;
    mae_projected?: number;
    coverage?: number;
    texture_size?: number[];
  } | null;
  smart?: {
    topology?: "voxel" | "quadriflow";
    boundaryEdges?: number;
    nonManifoldEdges?: number;
    inputFaces?: number;
    faces?: number;
    quads?: number;
    triangles?: number;
    textureSize?: number;
    bytes?: number;
    totalSeconds?: number;
  } | null;
}

export interface PixalReport {
  seconds?: number;
  quality?: string;
  texture?: number;
  faces?: number;
  bytes?: number;
  previewBytes?: number;
  lod1Bytes?: number;
  smartBytes?: number;
  promptId?: string;
  source?: string;
}

export interface JobProgress {
  stage?: string;
  status?: string;
  elapsedSeconds?: number;
  message?: string;
  /** Pixal3D/ComfyUI internals, rewritten by the GPU worker every few seconds. */
  promptId?: string;
  queuePosition?: number | null;
  nodeId?: string;
  nodeLabel?: string;
  nodeIndex?: number;
  nodeCount?: number;
  step?: number;
  steps?: number;
  fraction?: number;
  quality?: string;
  /** tail of the remote pipeline log, refreshed by the runner each poll */
  logTail?: string;
}

export interface Job {
  id: string;
  request_key: string;
  status: JobStatus;
  created: number;
  updated: number;
  error: string | null;
  result: string | null;
  progress: string | null;
  remote_workspace?: string | null;
  parent_job_id?: string | null;
  tags?: string | null;
  client_id?: string | null;
}

export interface BillingPlan {
  id: string;
  name: string;
  credits: number;
  amount_cents: number;
  price: string;
  unit: number;
  note: string;
  highlight: boolean;
}

export interface BillingInfo {
  enforce: boolean;
  provider: "alipay" | "stripe" | "unconfigured";
  currency: string;
  trialCredits: number;
  plans: BillingPlan[];
  configured: { alipay: boolean; stripe: boolean };
}

export interface LedgerEntry {
  id: string;
  delta: number;
  reason: string;
  ref: string | null;
  created: number;
}

export interface Order {
  id: string;
  plan: string;
  credits: number;
  amount_cents: number;
  currency: string;
  provider: string;
  status: "pending" | "paid" | "failed" | "expired" | "canceled";
  pay_url: string | null;
  qr_code: string | null;
  created: number;
  expires_at: number;
  paid_at: number | null;
}

export interface BillingMe {
  client_id: string;
  credits: number;
  enforce: boolean;
  provider: string;
  currency: string;
  trial_credits: number;
  plans: BillingPlan[];
  ledger: LedgerEntry[];
  orders: Order[];
}

export interface AuthUser {
  id: string;
  email: string | null;
  name: string | null;
  avatar_url: string | null;
  providers: string[];
  email_verified?: boolean;
}

export interface AuthMe {
  user: AuthUser | null;
  github: boolean;
  emailConfigured?: boolean;
  requireEmailVerify?: boolean;
}

export interface SceneRecord {
  id: string;
  name: string;
  data: string; // JSON-encoded placements
  created: number;
  updated: number;
}

export function parseResult(job?: Job | null): JobResult | null {
  if (!job || !job.result) return null;
  try {
    return JSON.parse(job.result) as JobResult;
  } catch {
    return null;
  }
}

export function parseProgress(job?: Job | null): JobProgress | null {
  if (!job || !job.progress) return null;
  try {
    return JSON.parse(job.progress) as JobProgress;
  } catch {
    return null;
  }
}

/**
 * Older runner versions stored the raw remote result dict in `error`. Showing
 * that to users is noise; point them at the log instead and keep real,
 * localized reasons untouched.
 */
export function formatJobError(message?: string | null): string {
  if (!message) return "";
  if (message.startsWith("Remote computation failed")) {
    return "远端管线在该阶段失败，具体原因见远程执行日志。";
  }
  return message;
}

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail =
        typeof body.detail === "string"
          ? body.detail
          : JSON.stringify(body.detail ?? body);
    } catch {
      /* keep statusText */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return (await res.json()) as T;
}

/**
 * Stable per-browser identity for credits and orders. It is a bookkeeping key,
 * not authentication; a real deployment should replace it with a login.
 */
export function clientId(): string {
  const key = "sf.client";
  try {
    const existing = localStorage.getItem(key);
    if (existing && /^[A-Za-z0-9._-]{6,64}$/.test(existing)) return existing;
    const next =
      typeof crypto !== "undefined" && "randomUUID" in crypto
        ? crypto.randomUUID()
        : `c-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
    localStorage.setItem(key, next);
    return next;
  } catch {
    return "anonymous";
  }
}

function withClient(init: RequestInit = {}): RequestInit {
  const headers = new Headers(init.headers);
  if (!headers.has("X-SF-Client")) headers.set("X-SF-Client", clientId());
  return { ...init, headers };
}

function jfetch<T>(path: string, init?: RequestInit, opts?: { client?: boolean }): Promise<T> {
  if (opts && opts.client === false) return fetch(path, init).then(handle<T>);
  return fetch(path, withClient(init)).then(handle<T>);
}

export interface JobLog {
  job: string;
  status?: string;
  text: string;
  lines?: number;
  bytes?: number;
  truncated?: boolean;
  updated?: number | null;
}

export interface GeneratedViews {
  id: string;
  views: { angle: string; url: string }[];
}

export interface SevaRun {
  id: string;
  anchorUrl: string | null;
  frameCount: number;
  frames: { index: number; url: string }[];
  run?: {
    profile?: string;
    orbit_degrees?: number;
    L_short?: number;
    seconds?: number;
    vram_peak_gb?: number;
    gpu?: string;
    num_targets?: number;
    frame_width?: number;
    frame_height?: number;
    traj?: string;
  };
  meshUrl?: string | null;
  meshBytes?: number | null;
  videoUrl?: string | null;
  inputVideoUrl?: string | null;
  geometry?: GeometryReport;
  sfm?: {
    mode?: string;
    inputImages?: number;
    registeredImages?: number;
    registeredRatio?: number;
    points3D?: number;
    meanReprojectionErrorPx?: number;
  };
}

export interface Health {
  status: string;
  inference?: string;
  queue_worker?: {
    online: boolean;
    mode?: string;
    seva?: boolean;
    target?: string;
    status?: string;
    active_job_id?: string | null;
    age_seconds?: number;
    last_error?: string | null;
    reason?: string;
  };
}

export const api = {
  generateReferenceViews: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return jfetch<Job>("/api/seva-view-jobs", { method: "POST", body: form });
  },
  reconstructSevaViews: (id: string) =>
    jfetch<Job>(`/api/seva-views/${encodeURIComponent(id)}/reconstruct`, { method: "POST" }),
  generateViews: (prompt: string) =>
    jfetch<GeneratedViews>("/api/generated-views", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    }),
  importViewSheet: (sheet: File) => {
    const form = new FormData();
    form.append("sheet", sheet);
    return jfetch<GeneratedViews>("/api/generated-views/import-sheet", {
      method: "POST",
      body: form,
    });
  },
  reconstructGeneratedViews: (id: string) =>
    jfetch<Job>(`/api/generated-views/${encodeURIComponent(id)}/reconstruct`, {
      method: "POST",
    }),
  rebuildJob: (id: string) =>
    jfetch<Job>(`/api/jobs/${encodeURIComponent(id)}/rebuild`, { method: "POST" }),
  health: () => jfetch<Health>("/api/health"),
  sevaRuns: () => jfetch<SevaRun[]>("/api/seva-views"),
  sevaRun: (id: string) =>
    jfetch<SevaRun>(`/api/seva-views/${encodeURIComponent(id)}`),
  jobs: () => jfetch<Job[]>("/api/jobs"),
  job: (id: string) => jfetch<Job>(`/api/jobs/${id}`),
  submitSevaJob: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return jfetch<Job>("/api/seva-jobs", { method: "POST", body: form });
  },
  submitPixalJob: (file: File, quality: "fast" | "standard" | "high") => {
    const form = new FormData();
    form.append("file", file);
    form.append("quality", quality);
    return jfetch<Job>("/api/pixal-jobs", { method: "POST", body: form });
  },
  submitPixalMvJob: (file: File, quality: "fast" | "standard" | "high") => {
    const form = new FormData();
    form.append("file", file);
    form.append("quality", quality);
    return jfetch<Job>("/api/pixal-mv-jobs", { method: "POST", body: form });
  },
  submitPixalAutoJob: (file: File, quality: "fast" | "standard" | "high") => {
    const form = new FormData();
    form.append("file", file);
    form.append("quality", quality);
    return jfetch<Job>("/api/pixal-auto-jobs", { method: "POST", body: form });
  },
  jobLog: (id: string, tail = 400) =>
    jfetch<JobLog>(`/api/jobs/${encodeURIComponent(id)}/log?tail=${tail}`),
  jobLogUrl: (id: string) => `/api/jobs/${encodeURIComponent(id)}/log?download=true`,
  jobViews: (id: string) =>
    jfetch<{ count: number; views: string[] }>(`/api/jobs/${encodeURIComponent(id)}/views`),
  meshUrl: (id: string, lod = false) => `/api/jobs/${id}/mesh${lod ? "?lod=1" : ""}`,
  smartMeshUrl: (id: string) => `/api/jobs/${id}/mesh-smart`,
  /** Same mesh URL, but asking for the decimated preview used by viewers. */
  previewMeshUrl: (url: string) => `${url}${url.includes("?") ? "&" : "?"}lod=1`,
  setJobTags: (id: string, tags: string) =>
    jfetch<Job>(`/api/jobs/${id}/tags`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tags }),
    }),
  scenes: () => jfetch<SceneRecord[]>("/api/scenes"),
  saveScene: (name: string, data: unknown) =>
    jfetch<SceneRecord>("/api/scenes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, data }),
    }),
  updateScene: (id: string, name: string, data: unknown) =>
    jfetch<SceneRecord>(`/api/scenes/${id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, data }),
    }),
  deleteScene: (id: string) =>
    jfetch<{ ok: boolean }>(`/api/scenes/${id}`, { method: "DELETE" }),
  submitReconstruction: (files: File[]): Promise<{ id: string }> => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    return jfetch<{ id: string }>("/api/reconstruction-jobs", {
      method: "POST",
      body: fd,
    });
  },
  billingPlans: () => jfetch<BillingInfo>("/api/billing/plans"),
  billingMe: () => jfetch<BillingMe>("/api/billing/me"),
  createOrder: (plan: string) =>
    jfetch<Order>("/api/orders", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ plan }),
    }),
  order: (id: string) => jfetch<Order>(`/api/orders/${encodeURIComponent(id)}`),
  orderStatus: (id: string) =>
    jfetch<{ id: string; status: string; plan: string; credits: number; amount_cents: number; currency: string }>(
      `/api/orders/${encodeURIComponent(id)}/status`,
      undefined,
      { client: false },
    ),
  orderQuery: (id: string) =>
    jfetch<{ order: Order; trade: Record<string, unknown> }>(
      `/api/orders/${encodeURIComponent(id)}/query`,
      { method: "POST" },
    ),
  // alipay.trade.page.pay returns an auto-submitting HTML form, never a URL.
  alipayForm: async (id: string): Promise<string> => {
    const response = await fetch(
      `/api/orders/${encodeURIComponent(id)}/pay-form`,
      withClient({ method: "POST" }),
    );
    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const body = await response.json();
        if (body?.detail) detail = String(body.detail);
      } catch {
        /* the error body was not JSON */
      }
      throw new Error(detail);
    }
    return response.text();
  },
  rigJob: (id: string) =>
    jfetch<Job>(`/api/jobs/${encodeURIComponent(id)}/rig`, { method: "POST" }),
  closeOrder: (id: string) =>
    jfetch<{ order: Order }>(`/api/orders/${encodeURIComponent(id)}/close`, {
      method: "POST",
    }),
  refundOrder: (id: string) =>
    jfetch<{ order: Order }>(`/api/orders/${encodeURIComponent(id)}/refund`, {
      method: "POST",
    }),
  authMe: () => jfetch<AuthMe>("/api/auth/me"),
  register: (email: string, password: string, name?: string) =>
    jfetch<{ user: AuthUser; verificationSent?: boolean }>("/api/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password, name: name || null }),
    }),
  login: (email: string, password: string) =>
    jfetch<{ user: AuthUser }>("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    }),
  verifyEmail: (token: string) =>
    jfetch<{ ok: boolean; user: AuthUser | null }>("/api/auth/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token }),
    }),
  requestVerification: (email: string) =>
    jfetch<{ ok: boolean; emailConfigured: boolean }>("/api/auth/verify-request", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email }),
    }),
  forgotPassword: (email: string) =>
    jfetch<{ ok: boolean; emailConfigured: boolean }>("/api/auth/password/forgot", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email }),
    }),
  resetPassword: (token: string, password: string) =>
    jfetch<{ ok: boolean }>("/api/auth/password/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token, password }),
    }),
  logout: () => jfetch<{ ok: boolean }>("/api/auth/logout", { method: "POST" }),
  /** Full-page navigation; the backend redirects back to /pricing?auth=… */
  githubLoginUrl: "/api/auth/github/login",
};
