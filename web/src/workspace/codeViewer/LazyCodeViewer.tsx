import { Component, Suspense, lazy, useEffect, useState, type ReactNode } from "react";
import { PlainText } from "../PreviewActions";
import type { CodeViewerProps } from "./CodeViewer";

const CodeViewerChunk = lazy(() => import("./CodeViewer"));

class ViewerErrorBoundary extends Component<
  { fallback: ReactNode; children: ReactNode },
  { failed: boolean }
> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

export function LazyCodeViewer(props: Omit<CodeViewerProps, "onMountError">) {
  const [mountFailed, setMountFailed] = useState(false);
  const resetKey = props.scrollKey || props.filename;

  useEffect(() => {
    setMountFailed(false);
  }, [resetKey]);

  const fallback = (
    <PlainText
      text={props.code}
      wrap={props.wrap ?? false}
      editable={props.editable}
      onChange={props.onChange}
      onSave={props.onSave}
      onBlur={props.onBlur}
      revealLine={props.revealLine}
      revealNonce={props.revealNonce}
      active={props.active}
      scrollKey={props.scrollKey}
    />
  );

  if (mountFailed) return fallback;

  return (
    <ViewerErrorBoundary key={resetKey} fallback={fallback}>
      <Suspense fallback={fallback}>
        <CodeViewerChunk {...props} onMountError={() => setMountFailed(true)} />
      </Suspense>
    </ViewerErrorBoundary>
  );
}
