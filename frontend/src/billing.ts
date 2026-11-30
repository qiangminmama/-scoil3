import { useCallback, useEffect, useState } from "react";
import { api, type BillingMe } from "./api";

let cached: BillingMe | null = null;

/** Shared credit balance with a tiny cache; payment success triggers a refetch. */
export function useBilling() {
  const [me, setMe] = useState<BillingMe | null>(cached);
  const [loading, setLoading] = useState(!cached);

  const reload = useCallback(async () => {
    try {
      const next = await api.billingMe();
      cached = next;
      setMe(next);
      return next;
    } catch {
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void reload();
    const refresh = () => {
      cached = null;
      void reload();
    };
    window.addEventListener("sf:billing", refresh);
    return () => window.removeEventListener("sf:billing", refresh);
  }, [reload]);

  return { me, loading, reload };
}

export function billingChanged() {
  cached = null;
  window.dispatchEvent(new Event("sf:billing"));
}
