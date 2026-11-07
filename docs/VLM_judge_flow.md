``` mermaid
flowchart TD
    A[Input Image] --> B[YOLO Object Detection]
    B --> C[Predictions]
    D[Ground Truth Annotations] --> E[Deterministic Matching]
    C --> E

    E --> F{Candidate Failures?}
    F -->|No| G[No Verified Failure]
    F -->|Yes| H[Groq VLM Adjudicator]

    A --> H
    C --> H
    D --> H
    H --> I{Adjudication Result}

    I -->|Verified Failure| J[Confirmed Hard Case]
    I -->|Rejected| K[Discard Candidate]
    I -->|Uncertain / Annotation Issue| L[Human Review]
```