"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { PipelineStepper } from "@/components/pipeline-stepper";
import { Button } from "@/components/ui/button";
import { Panel } from "@/components/ui/panel";
import { type JobStatus, watchJob } from "@/lib/api";

export default function AnalyzePage({ params }: { params: { jobId: string } }) {
  const router = useRouter();
  const [job, setJob] = useState<JobStatus | null>(null);
  const [lost, setLost] = useState<string | null>(null);

  useEffect(() => {
    return watchJob(
      params.jobId,
      (s) => {
        setJob(s);
        if (s.status === "done") router.replace(`/results/${s.job_id}`);
      },
      (e) =>
        setLost(
          e.status === 404
            ? "This analysis was not found. Results are kept for an hour, so it may have expired."
            : e.message,
        ),
    );
  }, [params.jobId, router]);

  const failed = job?.status === "failed";
  return (
    <div className="container max-w-2xl pt-12 sm:pt-20">
      <h1 className="display text-3xl sm:text-4xl">
        {failed || lost ? "The analysis did not finish" : "Analysing the night"}
      </h1>
      <p className="mt-3 text-ink-muted">{job?.filename ?? "Connecting to the analysis service"}</p>
      <Panel className="mt-8">
        <PipelineStepper
          step={job?.step ?? "reading"}
          status={job?.status ?? "queued"}
          progress={job?.progress ?? 0.05}
          message={job?.message}
        />
      </Panel>
      {(failed || lost) && (
        <div role="alert" className="mt-6">
          <p className="max-w-prose text-danger">{lost ?? job?.error ?? "Unknown error."}</p>
          <p className="mt-2 max-w-prose text-sm text-ink-muted">
            SomnusAI needs an EDF file with at least one EEG channel and at least 30 seconds of
            data. Recordings longer than 48 hours are not supported.
          </p>
          <Button asChild className="mt-6">
            <Link href="/">Choose another file</Link>
          </Button>
        </div>
      )}
    </div>
  );
}
