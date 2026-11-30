import { Component, ReactNode } from "react";

/**
 * Catches load failures of a single model (corrupt/truncated GLB, backend
 * down), notifies the parent so the placement can be removed, and renders a
 * small placeholder instead of crashing the whole page.
 */
export default class ModelBoundary extends Component<
  { children: ReactNode; onFail?: () => void },
  { err: string | null }
> {
  state = { err: null as string | null };
  static getDerivedStateFromError(e: Error) {
    // surface the real error for remote diagnosis before the auto-remove
    try {
      document.documentElement.dataset.sfBoundaryErr = String(
        e?.message ?? e,
      ).slice(0, 300);
    } catch { /* ignore */ }
    return { err: e.message?.slice(0, 160) ?? String(e) };
  }
  componentDidCatch() {
    this.props.onFail?.();
  }
  render() {
    if (this.state.err) {
      return (
        <mesh position={[0, 0.5, 0]}>
          <boxGeometry args={[1.2, 0.6, 0.6]} />
          <meshStandardMaterial color="#ff5f7e" transparent opacity={0.7} />
        </mesh>
      );
    }
    return this.props.children;
  }
}
