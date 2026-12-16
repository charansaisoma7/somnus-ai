import type { Metadata } from "next";
import Link from "next/link";

import { AblationChart } from "@/components/charts/ablation-chart";
import { Panel, PanelTitle } from "@/components/ui/panel";
import { formatNumber } from "@/lib/format";
import { MODEL } from "@/lib/model-summary";
import { STAGES, stageTextColor } from "@/lib/stages";

export const metadata: Metadata = {
  title: "The model",
  description:
    "SomnusNet architecture, held-out test results, baselines and context-length ablation.",
};

const PIPELINE = [
  {
    title: `${MODEL.model.seq_len} consecutive epochs`,
    body: `${(MODEL.model.seq_len * 30) / 60} minutes of ${MODEL.model.channel.replace("EEG ", "")} EEG at ${MODEL.model.sfreq} Hz, band-passed ${MODEL.model.bandpass_hz[0]}-${MODEL.model.bandpass_hz[1]} Hz and normalised per recording.`,
  },
  {
    title: "Epoch encoder",
    body: "Three 1D-CNN branches look at each 30 s epoch with first kernels of 0.5 s, 1 s and 4 s, from spindles to slow waves. BatchNorm, GELU, dropout.",
  },
  {
    title: "128-number summary per epoch",
    body: "The branches are pooled and merged into one embedding for each epoch.",
  },
  {
    title: "Bidirectional LSTM",
    body: "Reads the sequence of embeddings both ways, so each epoch is judged with what came before and after it.",
  },
  {
    title: "Five probabilities per epoch",
    body: "A linear head scores Wake, N1, N2, N3 and REM. Overlapping windows are averaged across the night.",
  },
];

export default function ModelPage() {
  const sel = MODEL.selected;
  const rows = [{ ...sel, name: `SomnusNet (L = ${MODEL.model.seq_len})` }, ...MODEL.baselines];
  const ab = MODEL.ablation;
  const checks = MODEL.model.export_checks;

  return (
    <div className="container pt-12 sm:pt-20">
      <h1 className="display text-[clamp(2.25rem,5vw,3.5rem)] leading-tight">
        How SomnusNet scores a night
      </h1>
      <p className="mt-6 max-w-prose text-lg text-ink-muted">
        A {(MODEL.model.n_parameters / 1000).toFixed(0)}k-parameter network trained on{" "}
        {MODEL.data.n_subjects.train} people from the Sleep-EDF database and tested on{" "}
        {MODEL.data.n_subjects.test} others it never saw. Every number on this page comes from that
        run.
      </p>

      <section className="mt-16" aria-labelledby="arch">
        <h2 id="arch" className="display text-3xl">
          Architecture
        </h2>
        <ol className="mt-8 grid gap-4 md:grid-cols-5">
          {PIPELINE.map((p, i) => (
            <li key={p.title} className="glass relative rounded-panel p-4">
              <span className="num text-sm text-ink-muted">{i + 1}</span>
              <h3 className="mt-1 font-semibold">{p.title}</h3>
              <p className="mt-2 text-sm text-ink-muted">{p.body}</p>
            </li>
          ))}
        </ol>
        <p className="mt-4 text-sm text-ink-muted">
          {MODEL.model.n_parameters.toLocaleString("en")} parameters. Served with ONNX Runtime on
          CPU: an 8-hour night takes {Math.round(checks.onnx_cpu_ms_per_8h_night)} ms; ONNX outputs
          match PyTorch to within {checks.max_abs_diff_onnx.toExponential(1)}.
        </p>
      </section>

      <section className="mt-16" aria-labelledby="results">
        <h2 id="results" className="display text-3xl">
          Held-out test results
        </h2>
        <p className="mt-4 max-w-prose text-ink-muted">
          {MODEL.data.n_subjects.test} people, {MODEL.data.n_recordings.test} nights,{" "}
          {MODEL.data.test_epochs.toLocaleString("en")} expert-scored epochs. The baselines use 23
          hand-made band-power features per epoch with two epochs of context on each side.
        </p>
        <Panel className="mt-6 overflow-x-auto p-0 sm:p-0">
          <table className="w-full min-w-[640px] text-sm">
            <caption className="sr-only">
              Accuracy, macro-F1, kappa and per-stage F1 on the test set
            </caption>
            <thead>
              <tr className="border-b border-line/10 text-left text-ink-muted">
                <th scope="col" className="px-4 py-3 font-medium sm:px-6">
                  Model
                </th>
                <th scope="col" className="px-3 py-3 text-right font-medium">
                  Accuracy
                </th>
                <th scope="col" className="px-3 py-3 text-right font-medium">
                  Macro-F1
                </th>
                <th scope="col" className="px-3 py-3 text-right font-medium">
                  Kappa
                </th>
                {STAGES.map((s) => (
                  <th key={s} scope="col" className="px-3 py-3 text-right font-medium">
                    F1 {s}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={r.name} className="border-b border-line/10 last:border-0">
                  <th
                    scope="row"
                    className={`px-4 py-3 text-left sm:px-6 ${i === 0 ? "font-semibold" : "font-normal"}`}
                  >
                    {r.name}
                  </th>
                  {[r.accuracy, r.macro_f1, r.kappa, ...STAGES.map((s) => r.per_class_f1[s])].map(
                    (v, k) => (
                      <td
                        key={k}
                        className={`num px-3 py-3 text-right ${i === 0 ? "font-semibold" : ""}`}
                      >
                        {formatNumber(v)}
                      </td>
                    ),
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>

        <div className="mt-6 grid gap-6 lg:grid-cols-2">
          <Panel>
            <PanelTitle>SomnusNet by stage</PanelTitle>
            <table className="mt-4 w-full text-sm">
              <caption className="sr-only">
                Precision, recall, F1 and number of test epochs per stage
              </caption>
              <thead>
                <tr className="text-left text-ink-muted">
                  <th scope="col" className="py-2 font-medium">
                    Stage
                  </th>
                  <th scope="col" className="py-2 text-right font-medium">
                    Precision
                  </th>
                  <th scope="col" className="py-2 text-right font-medium">
                    Recall
                  </th>
                  <th scope="col" className="py-2 text-right font-medium">
                    F1
                  </th>
                  <th scope="col" className="py-2 text-right font-medium">
                    Epochs
                  </th>
                </tr>
              </thead>
              <tbody>
                {STAGES.map((s) => {
                  const c = sel.per_class[s];
                  return (
                    <tr key={s} className="border-t border-line/10">
                      <th
                        scope="row"
                        className="py-2 text-left font-semibold"
                        style={{ color: stageTextColor(s) }}
                      >
                        {s}
                      </th>
                      <td className="num py-2 text-right">{formatNumber(c.precision)}</td>
                      <td className="num py-2 text-right">{formatNumber(c.recall)}</td>
                      <td className="num py-2 text-right">{formatNumber(c.f1)}</td>
                      <td className="num py-2 text-right text-ink-muted">
                        {c.support.toLocaleString("en")}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p className="mt-4 text-sm text-ink-muted">
              N1 has high recall but low precision: the model calls N1 more often than the expert
              did, mostly in epochs the expert scored Wake, N2 or REM.
            </p>
          </Panel>
          <Panel className="flex flex-col">
            <PanelTitle>Where the mistakes are</PanelTitle>
            <p className="mt-2 text-sm text-ink-muted">
              The confusion matrix shows, for every stage the expert scored, what the model said
              instead. The largest single error is deep sleep (N3) scored as N2:{" "}
              {formatNumber((sel.confusion_matrix[3][2] / sel.per_class.N3.support) * 100, 0)}% of
              N3 epochs.
            </p>
            <Link
              href="/model/confusion"
              className="mt-auto inline-block pt-6 font-medium text-accent underline-offset-4 hover:underline"
            >
              Open the confusion matrix
            </Link>
          </Panel>
        </div>
      </section>

      <section className="mt-16" aria-labelledby="ablation">
        <h2 id="ablation" className="display text-3xl">
          How much context helps
        </h2>
        <p className="mt-4 max-w-prose text-ink-muted">
          The same network trained with L = 1 to 15 epochs of context. Going from one epoch to three
          is the big step, especially for N1. Beyond that the differences are within the noise of a{" "}
          {MODEL.data.n_subjects.test}-person test set. L = {ab.selected_seq_len} was chosen because
          it scored best on the <em>validation</em> people; picking by test score would leak the
          test set into the model.
        </p>
        <div className="mt-6 grid gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
          <Panel>
            <AblationChart rows={ab.rows} selected={ab.selected_seq_len} />
          </Panel>
          <Panel className="overflow-x-auto">
            <table className="w-full text-sm">
              <caption className="mb-3 text-left font-semibold text-ink">Every run</caption>
              <thead>
                <tr className="text-left text-ink-muted">
                  <th scope="col" className="py-2 font-medium">
                    L
                  </th>
                  <th scope="col" className="py-2 text-right font-medium">
                    Val. F1
                  </th>
                  <th scope="col" className="py-2 text-right font-medium">
                    Test F1
                  </th>
                  <th scope="col" className="py-2 text-right font-medium">
                    Kappa
                  </th>
                  <th scope="col" className="py-2 text-right font-medium">
                    N1 F1
                  </th>
                </tr>
              </thead>
              <tbody>
                {ab.rows.map((r) => (
                  <tr key={r.seq_len} className="border-t border-line/10">
                    <th scope="row" className="num py-2 text-left font-normal">
                      {r.seq_len}
                      {r.seq_len === ab.selected_seq_len && (
                        <span className="ml-2 text-ink-muted">selected</span>
                      )}
                    </th>
                    <td className="num py-2 text-right">{formatNumber(r.val_macro_f1)}</td>
                    <td className="num py-2 text-right">{formatNumber(r.test_macro_f1)}</td>
                    <td className="num py-2 text-right">{formatNumber(r.test_kappa)}</td>
                    <td className="num py-2 text-right">{formatNumber(r.test_f1_n1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-4 text-sm text-ink-muted">
              One run per L, seed 42, no repeats, so no error bars.
            </p>
          </Panel>
        </div>
      </section>

      <section className="mt-16" aria-labelledby="limits">
        <h2 id="limits" className="display text-3xl">
          Limits
        </h2>
        <ul className="mt-6 max-w-prose list-disc space-y-3 pl-5 text-ink-muted">
          <li>
            Trained on a subset:{" "}
            {MODEL.data.n_subjects.train + MODEL.data.n_subjects.val + MODEL.data.n_subjects.test}{" "}
            of the 78 Sleep-EDF sleep-cassette subjects, on a CPU. A notebook to train on all of
            them is included but has not been run, so no full-dataset results are claimed.
          </li>
          <li>
            Healthy adults, one recording system and one electrode montage. Expect worse results on
            other devices, home recordings or people with sleep disorders.
          </li>
          <li>The probabilities are not calibrated. A confident prediction can still be wrong.</li>
          <li>
            <strong className="text-ink">Educational project, not a medical device.</strong> It must
            not be used for diagnosis or any clinical decision.
          </li>
        </ul>
      </section>
    </div>
  );
}
