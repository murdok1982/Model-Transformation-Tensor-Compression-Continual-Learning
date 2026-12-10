import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { ApiError } from "./api";
import type { JobRecord } from "./types";

export interface AsyncStateResult<T> {
  data: T | null;
  error: ApiError | Error | null;
  loading: boolean;
  reload: () => void;
}

export function useAsync<T>(loader: () => Promise<T>, deps: unknown[] = []): AsyncStateResult<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [loading, setLoading] = useState(true);
  const mounted = useRef(true);
  const key = JSON.stringify(deps);

  const reload = useCallback(() => {
    setLoading(true);
    setError(null);
    loader()
      .then((value) => {
        if (mounted.current) setData(value);
      })
      .catch((err: ApiError | Error) => {
        if (mounted.current) setError(err);
      })
      .finally(() => {
        if (mounted.current) setLoading(false);
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  useEffect(() => {
    mounted.current = true;
    reload();
    return () => {
      mounted.current = false;
    };
  }, [reload]);

  return { data, error, loading, reload };
}

export function useJob(jobId: string | null): { job: JobRecord | null; error: Error | null } {
  const [job, setJob] = useState<JobRecord | null>(null);
  const [error, setError] = useState<Error | null>(null);
  useEffect(() => {
    if (!jobId) {
      setJob(null);
      return;
    }
    let active = true;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const next = await api.job(jobId);
        if (!active) return;
        setJob(next);
        if (["QUEUED", "RUNNING"].includes(next.state)) {
          timer = window.setTimeout(poll, 900);
        }
      } catch (err) {
        if (active) setError(err as Error);
      }
    };
    poll();
    return () => {
      active = false;
      if (timer) window.clearTimeout(timer);
    };
  }, [jobId]);
  return { job, error };
}

export function useInterval(callback: () => void, delay: number | null): void {
  const saved = useRef(callback);
  useEffect(() => {
    saved.current = callback;
  }, [callback]);
  useEffect(() => {
    if (delay === null) return;
    const id = window.setInterval(() => saved.current(), delay);
    return () => window.clearInterval(id);
  }, [delay]);
}
