import Link from "next/link";

import { EegRecorder } from "@/components/landing/eeg-recorder";
import { DemoButton, UploadPanel } from "@/components/landing/start-analysis";
import { Panel } from "@/components/ui/panel";
import { formatNumber } from "@/lib/format";
import { MODEL } from "@/lib/model-summary";
import { STAGES, stageTextColor } from "@/lib/stages";

const STEPS = [
  {
    title: "Upload an overnight EDF",
    body: "SomnusAI picks the Fpz-Cz channel (or the first EEG channel), filters it to 0.3-35 Hz and resamples it to 100 Hz.",
  },
  {
    title: "Cut it into 30-second epochs",
    body: "The same unit sleep technicians score by hand, page by page.",
  },
  {
    title: "Score each epoch in context",
    body: `A convolutional network reads each epoch's waveform; a bidirectional LSTM looks at the ${(MODEL.model.seq_len * 30) / 60} minutes around it, the way a scorer checks neighbouring pages.`,
  },
  {
    title: "Draw the night",
    body: "A hypnogram, time in each stage, sleep efficiency, latencies and how confident the model was about every epoch.",
  },
];

export default function Home() {
  const sel = MODEL.selected;
  const rows = [
    { name: "SomnusNet (this model)", value: sel.macro_f1, primary: true },
    { name: "Band power + LightGBM", value: MODEL.baselines[0].macro_f1, primary: false },
    {
      name: "Band power + logistic regression",
      value: MODEL.baselines[1].macro_f1,
      primary: false,
    },
  ];
  return (
    <>
      <section className="container pt-12 sm:pt-20">
        <div className="grid gap-8 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)] lg:gap-12">
          <div>
            <h1 className="display text-[clamp(2.5rem,6vw,4.5rem)] leading-[1.02] text-ink">
              Read a night of sleep from one EEG channel.
            </h1>
            <p className="mt-6 max-w-prose text-lg text-ink-muted">
              Upload an overnight recording and SomnusAI scores every 30 seconds as Wake, N1, N2, N3
              or REM, then draws the night as a hypnogram, with how sure the model was about each
              epoch.
            </p>
            <DemoButton className="mt-8" />
            <p className="mt-3 text-sm text-ink-muted">
              The demo runs the full pipeline on a real night from a person the model never saw.
            </p>
          </div>
          <UploadPanel />
        </div>

        <Panel
          as="section"
          aria-label="What sleep stages look like in EEG"
          className="glass-solid mt-12 [contain:paint]"
        >
          <EegRecorder />
        </Panel>
      </section>

      <section className="container mt-24" aria-labelledby="how">
        <h2 id="how" className="display text-3xl">
          How it works
        </h2>
        <ol className="mt-8 grid gap-8 sm:grid-cols-2 lg:grid-cols-4">
          {STEPS.map((s, i) => (
            <li key={s.title}>
              <span className="num display text-2xl text-ink-muted">{i + 1}</span>
              <h3 className="mt-2 font-semibold">{s.title}</h3>
              <p className="mt-2 text-sm text-ink-muted">{s.body}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="container mt-24" aria-labelledby="results">
        <div className="grid gap-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:gap-12">
          <div>
            <h2 id="results" className="display text-3xl">
              How often it agrees with sleep experts
            </h2>
            <p className="mt-4 max-w-prose text-ink-muted">
              Tested on {MODEL.data.n_subjects.test} people (
              {MODEL.data.test_epochs.toLocaleString("en")} epochs) who were kept out of training
              and model selection. Cohen&apos;s kappa against the expert scoring is{" "}
              {formatNumber(sel.kappa, 2)}. For comparison, two human experts scoring the same
              recordings were reported to agree at a kappa of 0.76 (Danker-Hopfe et al., 2009).
            </p>
            <p className="mt-4 max-w-prose text-ink-muted">
              N1 is still the weak spot (F1 {formatNumber(sel.per_class_f1.N1, 2)}), as it is for
              human scorers. The model was trained on {MODEL.data.n_subjects.train} healthy adults
              only, on a CPU.
            </p>
            <Link
              href="/model"
              className="mt-6 inline-block font-medium text-accent underline-offset-4 hover:underline"
            >
              See the full evaluation
            </Link>
          </div>
          <Panel>
            <h3 className="font-semibold">Macro-F1 on the held-out test set</h3>
            <p className="text-sm text-ink-muted">Average of the five per-stage F1 scores</p>
            <dl className="mt-6 space-y-4">
              {rows.map((r) => (
                <div key={r.name} className="grid grid-cols-[1fr_auto] gap-x-4 text-sm">
                  <dt className={r.primary ? "font-medium text-ink" : "text-ink-muted"}>
                    {r.name}
                  </dt>
                  <dd className="contents">
                    <span className="num text-right font-medium">{formatNumber(r.value)}</span>
                    <span className="col-span-2 mt-1.5 h-2 rounded-full bg-ink/10" aria-hidden>
                      <span
                        className={
                          r.primary
                            ? "block h-full rounded-full bg-accent"
                            : "block h-full rounded-full bg-ink-muted/50"
                        }
                        style={{ width: `${r.value * 100}%` }}
                      />
                    </span>
                  </dd>
                </div>
              ))}
            </dl>
            <h3 className="mt-8 font-semibold">SomnusNet F1 by stage</h3>
            <ul className="mt-4 grid grid-cols-5 gap-2 text-center">
              {STAGES.map((s, k) => (
                <li key={s} className="rounded-control bg-ink/5 px-1 py-3">
                  <span
                    className="block text-sm font-semibold"
                    style={{ color: stageTextColor(k) }}
                  >
                    {s}
                  </span>
                  <span className="num mt-1 block text-sm">
                    {formatNumber(sel.per_class_f1[s], 2)}
                  </span>
                </li>
              ))}
            </ul>
          </Panel>
        </div>
      </section>
    </>
  );
}
