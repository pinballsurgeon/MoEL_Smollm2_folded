---
base_model: HuggingFaceTB/SmolLM2-135M
pipeline_tag: text-generation
---

# folded-smollm2

BF16 factors for attention output projections 10–21, indexed from zero. Load with the accompanying projection loader and the SmolLM2-135M base identified by SHA-256 in the manifest.

Activation-weighted SVD initialization was followed by five selected updates at a rate of 0.00003. On nine document prefixes, teacher KL was 0.02300 and top token agreement was 90.53%. These measurements characterize a small development panel.

Base model and tokenizer by HuggingFaceTB.
