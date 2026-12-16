import type { Metadata } from "next";
import Link from "next/link";

import { ConfusionMatrix } from "@/components/charts/confusion-matrix";
import { Panel } from "@/components/ui/panel";
import { MODEL } from "@/lib/model-summary";

export const metadata: Metadata = {
  title: "Confusion matrix",
  description: "Which sleep stages SomnusNet confuses on the held-out Sleep-EDF test set.",
};

export default function ConfusionPage() {
  return (
    <div className="container max-w-4xl pt-12 sm:pt-20">
      <Link
        href="/model"
        className="text-sm text-ink-muted underline-offset-4 hover:text-ink hover:underline"
      >
        The model
      </Link>
      <h1 className="display mt-2 text-[clamp(2.25rem,5vw,3.5rem)] leading-tight">
        Which stages get mixed up
      </h1>
      <p className="mt-6 max-w-prose text-lg text-ink-muted">
        All {MODEL.data.test_epochs.toLocaleString("en")} expert-scored epochs from the{" "}
        {MODEL.data.n_subjects.test} test people. Each row adds up to 100%: it is everything the
        expert called one stage, split by what SomnusNet said. Move through the cells with the arrow
        keys.
      </p>
      <Panel className="mt-10">
        <ConfusionMatrix matrix={MODEL.selected.confusion_matrix} />
      </Panel>
      <div className="mt-10 max-w-prose space-y-4 text-ink-muted">
        <p>
          The pattern matches what is known about human scoring: N1, a short transition stage, is
          the hardest; the boundary between N2 and N3 depends on how much of an epoch is slow waves,
          which is a judgement call; and REM and N1 look alike in a single EEG channel without
          eye-movement or muscle signals.
        </p>
      </div>
    </div>
  );
}
