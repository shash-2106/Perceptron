``` mermaid
flowchart TD
    A[Input Image] --> B[YOLO Predictions]
    C[Ground Truth] --> D[Task 1: VLM Judge]
    B --> D
    A --> D

    D --> E{Overall Status}
    E -->|Rejected| F[Discard]
    E -->|Uncertain| G[Human Review]
    E -->|Verified Failure| H[Validate Individual Decisions]

    H --> I{Confirmed Failures Exist?}
    I -->|No| F
    I -->|Yes| J[Generate Case ID]

    J --> K[Compute SHA-256]
    K --> L[Check Duplicate]
    L -->|Duplicate| M[Raise DuplicateCaseError]
    L -->|New Case| N[Copy Image]

    N --> O[Write Annotation JSON]
    O --> P[Insert Metadata into SQLite]
    P --> Q[Persisted Hard Case]
```