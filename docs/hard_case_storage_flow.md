``` mermaid
flowchart TD
    A[Task 1: VLM Judge Output] --> B{Status?}
    B -->|verified_failure| C[Validate Case]
    B -->|rejected| D[Discard]
    B -->|uncertain| E[Exclude from Hard Cases]
    C --> F[Copy Image]
    C --> G[Save Annotation JSON]
    F --> H[Calculate SHA-256]
    G --> I[Create Metadata Record]
    H --> I
    I --> J[(SQLite Database)]
    J --> K[Search and Retrieval] 
```