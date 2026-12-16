import { resultUrl } from "@/lib/api";

import { ResultsView } from "./results-view";

export default function ResultsPage({ params }: { params: { jobId: string } }) {
  return (
    <>
      {/* Start downloading the result while the page's JavaScript loads. */}
      <link rel="preload" href={resultUrl(params.jobId)} as="fetch" crossOrigin="anonymous" />
      <ResultsView jobId={params.jobId} />
    </>
  );
}
