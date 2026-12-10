import type { ReactNode } from "react";
import type { AsyncStateResult } from "../lib/hooks";
import { ErrorBanner, SkeletonPage } from "./ui";

export function AsyncState<T>({
  state,
  children,
  skeleton,
}: {
  state: AsyncStateResult<T>;
  children: (data: T) => ReactNode;
  skeleton?: ReactNode;
}) {
  if (state.loading && state.data === null) {
    return <>{skeleton ?? <SkeletonPage />}</>;
  }
  if (state.error) {
    return <ErrorBanner error={state.error} onRetry={state.reload} />;
  }
  if (state.data === null) {
    return <SkeletonPage />;
  }
  return <>{children(state.data)}</>;
}
