export type ScreeningStatus =
  | 'LEAF_DETECTED'
  | 'NON_LEAF'
  | 'UNCERTAIN'
  | 'INVALID_IMAGE'
  | 'MODEL_UNAVAILABLE'

export type DiagnosisStatus =
  | 'SUPPORTED'
  | 'UNSUPPORTED'
  | 'UNCERTAIN'
  | 'NOT_APPLICABLE'
  | 'UNAVAILABLE'

export interface PredictionResult {
  status: ScreeningStatus
  is_leaf: boolean | null
  leaf_score: number | null
  diagnosis_status: DiagnosisStatus
  crop: string | null
  disease: string | null
  canonical_label?: string | null
  disease_score: number | null
  calibrated?: {
    leaf_gate?: boolean
    disease_temperature?: number | null
  } | null
  reason: string
  quality_warnings: string[]
  model_version: string
  inference_ms: number
  localization: null
}

export interface SupportedClass {
  id: number
  canonical_label: string
  crop: string
  disease: string
  display_name: string
}

export interface ModelInfo {
  model_version: string
  backbone: string
  weights_source: string
  model_ready: boolean
  localization_supported: boolean
  classification_mode: string
  supported_classes: SupportedClass[]
  thresholds: {
    calibrated?: boolean
    leaf_gate?: { reject_threshold: number; accept_threshold: number }
    disease_gate?: {
      temperature: number
      min_confidence: number
      min_margin: number
      max_ood_distance: number | null
    }
  } | null
  artifact_bytes: number | null
  artifact_sha256: string | null
  disclaimer: string
}

export interface EvaluationData {
  available: boolean
  reason?: string
  model_version?: string
  artifact_mb?: number
  artifact_bytes?: number
  controlled_test?: {
    leaf_screening: {
      total_samples: number
      actual_leaves: number
      actual_non_leaves: number
      actual_hard_negatives: number
      leaf_acceptance_recall: number
      leaf_precision: number
      strict_negative_rejection: number
      hard_negative_strict_rejection: number | null
      false_acceptance_rate: number
      balanced_accuracy: number
    }
    disease_classification: {
      total_supported_samples: number
      macro_f1: number
      weighted_f1: number
      end_to_end_accuracy: number
      selective_accuracy: number
      coverage: number
      per_class?: Record<
        string,
        { precision: number; recall: number; f1: number; support: number }
      >
    }
  }
  field_test_plantdoc?: {
    leaf_screening?: {
      total_samples?: number
      leaf_acceptance_recall?: number
    }
    disease_classification?: {
      total_supported_samples?: number
      macro_f1?: number
      end_to_end_accuracy?: number
      coverage?: number
    }
  }
  ood_test?: {
    total_ood_leaves: number
    leaf_acceptance_recall: number
    unknown_species_false_diagnosis_rate: number
  }
  latency_cpu?: {
    p50_ms: number
    p95_ms: number
    mean_ms: number
  }
}
