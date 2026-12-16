"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { Dashboard } from "@/components/results/dashboard";
import { Button } from "@/components/ui/button";
import { Panel, Skeleton } from "@/components/ui/panel";
import { ApiError, getResult, type AnalysisResult } from "@/lib/api";

export function ResultsView({ jobId }: { jobId: string }) {
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  useEffect(() => {
    let live = true;
    getResult(jobId)
      .then((r) => live && setResult(r))
      .catch(
        (e: unknown) => live && setError(e instanceof ApiError ? e : new ApiError(String(e), 0)),
      );
    return () => {
      live = false;
    };
  }, [jobId]);

  if (error) {
    const expired = error.status === 404;
    const pending = error.status === 409;
    return (
      <div className="container max-w-2xl pt-12 sm:pt-20" role="alert">
        <h1 className="display text-3xl sm:text-4xl">
          {expired
            ? "These results have expired"
            : pending
              ? "This analysis is not finished"
              : "The results could not be loaded"}
        </h1>
        <p className="mt-4 max-w-prose text-ink-muted">
          {expired
            ? "Results are deleted an hour after the analysis, together with the signal. Upload the file again to see them."
            : error.message}
        </p>
        <Button asChild className="mt-8">
          {pending ? (
            <Link href={`/analyze/${jobId}`}>Follow its progress</Link>
          ) : (
            <Link href="/">Back to the start</Link>
          )}
        </Button>
      </div>
    );
  }

  if (!result) return <DashboardSkeleton />;
  return <Dashboard result={result} />;
}

function DashboardSkeleton() {
  return (
    <div className="container pt-8 sm:pt-12" aria-busy="true" aria-label="Loading results">
      <Skeleton className="h-10 w-2/3 max-w-md" />
      <Skeleton className="mt-3 h-5 w-1/2 max-w-sm" />
      <Panel className="mt-8">
        <Skeleton className="h-5 w-48" />
        <Skeleton className="mt-6 h-[260px] w-full" />
        <Skeleton className="mt-4 h-7 w-full" />
      </Panel>
      <div className="mt-6 grid gap-6 lg:grid-cols-[3fr_2fr]">
        <Panel>
          <Skeleton className="h-[300px] w-full" />
        </Panel>
        <Panel>
          <Skeleton className="h-[300px] w-full" />
        </Panel>
      </div>
    </div>
  );
}
