# LeafGuard AI — Independent Evaluation Report

- **Model Version:** `leafguard-mv3small-v2.0.0`
- **Artifact Size:** 4.613 MB (4837442 bytes)
- **Artifact SHA-256:** `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`
- **CPU Latency:** p50=12.09 ms, p95=15.12 ms

## Controlled Test (`test_controlled`)
- Samples: 888 (Leaves: 714, Negatives: 174, Hard Negatives: 57)
- Leaf Acceptance Recall: 0.9986 (95% Wilson CI: (0.9921, 0.9998))
- Strict Negative Rejection: 1.0 (95% Wilson CI: (0.9784, 1.0))
- Hard Negative Rejection: 1.0 (95% Wilson CI: (0.9369, 1.0))
- False Acceptance Rate: 0.0
- Disease Macro-F1 (selective): 0.9383 | End-to-End Accuracy: 0.8894 | Coverage: 0.9426

## Field Test (`test_field` — PlantDoc Official Test)
- Samples: 222
- Leaf Acceptance Recall: 0.9865
- Disease Macro-F1 (selective): 0.522 | End-to-End Accuracy: 0.2883 | Coverage: 0.4505

## OOD Unseen Crops (`test_ood`)
- Samples: 1
- Leaf Acceptance Recall: 1.0
- Unknown Species False Diagnosis Rate: 0.0
