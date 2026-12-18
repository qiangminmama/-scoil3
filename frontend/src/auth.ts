import { useCallback, useEffect, useState } from "react";
import { api, type AuthMe } from "./api";

let cached: AuthMe | null = null;

/** Current sign-in state. `user` is null for anonymous visitors. */
export function useAuth() {
  const [state, setState] = useState<AuthMe | null>(cached);

  const reload = useCallback(async () => {
    try {
      const next = await api.authMe();
      cached = next;
      setState(next);
      return next;
    } catch {
      return null;
    }
  }, []);

  useEffect(() => {
    void reload();
    const refresh = () => void reload();
    window.addEventListener("sf:auth", refresh);
    return () => window.removeEventListener("sf:auth", refresh);
  }, [reload]);

  return {
    user: state?.user ?? null,
    github: state?.github ?? false,
    emailConfigured: state?.emailConfigured ?? false,
    requireEmailVerify: state?.requireEmailVerify ?? false,
    reload,
  };
}

/** Call after login/logout/register so every subscriber refetches identity and credits. */
export function authChanged() {
  cached = null;
  window.dispatchEvent(new Event("sf:auth"));
  window.dispatchEvent(new Event("sf:billing"));
}
