```mermaid
flowchart TD
    subgraph Frontline_UI ["Frontline Interface"]
        A["Frontline Staff / ARM"] -->|1. Submit Policy Question| B["Web UI (Streamlit / Orchestrate)"]
    end

    subgraph Agentic_Pipeline ["ARM Copilot Pipeline"]
        B -->|2. Direct Query| C{"Routing Model (Fast Classifier)"}
        
        C -->|3. Identify Topic Area| D[("Supabase pgvector\n(Chunked Policy Clauses)")]
        
        D -->|4. Top Matching Clauses| E[" Answer Model (LLM)"]
        
        E -->|5. Structured Draft Card| F{"Guardrails AI Validator"}
        
        F -- "Check Failed (Uncited / Hallucinated)" --> G["1x Retry / Desk Head Escalation"]
        F -- "Check Passed (Verbatim Citation)" --> H["Verified Fact Card & Exact Quotes"]
    end

    subgraph Audit_Governance ["Responsible AI & Governance"]
        H --> B
        H -.-> I[("Audit Log & Decision Trace")]
    end

    classDef pass fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef fail fill:#ffebee,stroke:#d32f2f,stroke-width:2px;
    classDef comp fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;
    class H pass;
    class G fail;
    class F,C comp;
```
