/** Sleep stages, in model output order (matches the API's `stages`). */
export const STAGES = ["Wake", "N1", "N2", "N3", "REM"] as const;
export type Stage = (typeof STAGES)[number];

const KEY: Record<Stage, string> = {
  Wake: "wake",
  N1: "n1",
  N2: "n2",
  N3: "n3",
  REM: "rem",
};

/** CSS colour for a stage (follows the light/dark theme). */
export function stageColor(stage: Stage | number, alpha = 1): string {
  const name = typeof stage === "number" ? STAGES[stage] : stage;
  return `rgb(var(--stage-${KEY[name]}) / ${alpha})`;
}

/** Colour for a stage name set as text (meets 4.5:1 on panels in both themes). */
export function stageTextColor(stage: Stage | number): string {
  const name = typeof stage === "number" ? STAGES[stage] : stage;
  return `rgb(var(--stage-${KEY[name]}-text))`;
}

/** Hypnogram rows from top to bottom (clinical convention: REM drawn high). */
export const HYPNOGRAM_ORDER: Stage[] = ["Wake", "REM", "N1", "N2", "N3"];

export const STAGE_DESCRIPTION: Record<Stage, string> = {
  Wake: "Awake, including quiet wakefulness with eyes closed.",
  N1: "Light sleep at the transition from wake. Hard to score, even for experts.",
  N2: "Stable light sleep with spindles and K-complexes; most of the night.",
  N3: "Deep, slow-wave sleep, concentrated early in the night.",
  REM: "Dreaming sleep with low-voltage EEG, in cycles that lengthen towards morning.",
};
