/**
 * Real evaluation numbers, generated from reports/metrics.json and
 * ml/models/model.json by scripts/export_frontend_assets.py. Never edit the
 * JSON by hand.
 */
import summary from "@/generated/model-summary.json";

import type { Stage } from "@/lib/stages";

interface Brief {
  name: string;
  accuracy: number;
  macro_f1: number;
  kappa: number;
  per_class_f1: Record<Stage, number>;
}

export interface AblationRow {
  seq_len: number;
  val_macro_f1: number;
  test_macro_f1: number;
  test_kappa: number;
  test_accuracy: number;
  test_f1_n1: number;
  best_epoch: number;
}

export interface ModelSummary {
  stages: Stage[];
  model: {
    name: string;
    version: string;
    architecture: string;
    n_parameters: number;
    seq_len: number;
    sfreq: number;
    channel: string;
    bandpass_hz: [number, number];
    export_checks: {
      max_abs_diff_onnx: number;
      max_abs_diff_torchscript: number;
      onnx_cpu_ms_per_8h_night: number;
    };
  };
  data: {
    source: string;
    n_subjects: { train: number; val: number; test: number };
    n_recordings: { train: number; val: number; test: number };
    test_epochs: number;
  };
  selected: Brief & {
    per_class: Record<Stage, { f1: number; precision: number; recall: number; support: number }>;
    confusion_matrix: number[][];
    val_macro_f1: number;
    best_epoch: number;
    train_seconds: number;
  };
  baselines: Brief[];
  ablation: {
    data_source: string;
    selected_by: string;
    selected_seq_len: number;
    rows: AblationRow[];
  };
}

export const MODEL = summary as unknown as ModelSummary;
