``` mermaid
flowchart TD
    A[VLM Adjudication] --> B{Valid Response Structure?}
    B -->|No| C[Reject Response]
    B -->|Yes| D{Decision = Confirmed?}

    D -->|No| E[Rejected / Uncertain]
    D -->|Yes| F{Valid Failure References?}

    F -->|No| C
    F -->|Yes| G{Reasoning Passes Basic Checks?}

    G -->|No| E
    G -->|Yes| H{Annotation Issue?}

    H -->|Yes| I[Human Review]
    H -->|No| J[Accept as Verified Hard Case]
```