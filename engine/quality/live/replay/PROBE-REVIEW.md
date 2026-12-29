# Evidence boundaries for the CPU probes

The programs are standalone experiments for the M06 CPU engine. Run each probe as a single process with a dedicated model window. Publish only source, synthetic inputs, validated numeric tables and clearly identified test fixtures. Model downloads, service control and production configuration are outside the probes.

| Probe | What is measured | Interpretation limit |
|---|---|---|
| Router | All 40 target MoE layers are inspected on each verification call. The same hooks and reads run in the matched control. | Reduced assignments and unique expert counts describe the current verification blocks. They do not measure DRAM traffic. Each approximate rule can change output, length and the sequence of future blocks. |
| Relaxed acceptance | A proposed non-EOG token can replace a different non-EOG winner within 0.25 logits. | A token match on a sample with no relaxed accepts gives no intervention evidence. |
| MTP projection | A temporary CPU matrix replaces only the active draft projection. Compact outputs are restored to token-ID space before sampling. | M06-specific callback behavior is required. The target uses its full head. Changing the verification batch shape can still change greedy choices through finite-precision arithmetic. |
| Draft quantization | Plain Q6_K and Q4_0 use standard row storage. The control can use repacked storage. | Compare Q4_0 with plain Q6_K before attributing a timing change to quantization. Setup cost is separate. |
| Adaptive width | The stock adaptive arm and measured-utility arm are distinct. Only the latter measures per-width verification times and draft probabilities here. | All draft calls are charged. The controller estimates future union size from past adjacent overlap. The oracle union is unknown. |
| External draft | A separate model and context generate tokens. The code checks token-ID text, EOG, control behavior and prompt tokenization. It records use of built-in draft-simple versus compatibility fallback. | The eager and deferred arms pay prompt synchronization at different times. Compare total prefill plus decode alongside decode-only rate. The Qwen 0.8B Q4_0 arm is one substitute model. |
| Self-draft | A second context shares KAT weights and prunes draft experts. The target keeps all experts and rolls back rejected tokens. | This tests top-k expert pruning, not layer omission. The per-position branch synchronization overhead is included. |
| Head distributions | Full probability TVD, top-40-renormalized TVD and argmax measured on identical captured hidden states. | Kernel timing excludes the transformer, request handling and sampling. Cold IDs from 32768 onward and probability mass outside the top 40 are different definitions of tail. |
| Centroids | The exact scan and centroid screening use the same quantized activations. | Cosine grouping is restricted to 512-row tiles. The numerical guard and sampled agreement do not prove universal pruning safety. |

## Review rules

* Compare summed generated tokens against summed decode seconds for matched prompts. Report accepted counts and the first differing token position. Even a complete token match on these short prompts establishes only sample parity.
* Verify the selected control, full case grid and all requested arms. Preserve failed attempts separately. Empty, truncated or inactive interventions never qualify for a speed claim.
* The greedy loops check that the selected logit is finite. They do not exhaustively validate every losing logit. The distribution replay checks all entries of every compared row.
* The runner uses engine-specific mutable GGML graph nodes. It assumes a synchronous CPU graph slice with matching GET_ROWS shapes, support for negative expert sentinel IDs and no simultaneous inference using that context. The draft head pointer and output width are restored before delivery. Neither branch is a portable public API or a deployment recommendation.
* Inspect the generated code or run the separate functional grader before making a coding-quality claim. Decoded tokens include EOG. The individual probes exclude model loading, queueing, network overhead and service slots.
