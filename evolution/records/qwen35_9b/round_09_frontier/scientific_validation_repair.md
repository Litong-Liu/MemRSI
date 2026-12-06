# Round 09 proposal scientific validation

The Qwen proposer emitted one mechanically valid JSON proposal, preserved at
`artifacts/learning_harness_evolution_qwen_v1/round_09_frontier/proposer/qwen35_bf16_v1/proposal.json`
with SHA-256
`326b4df4d815337ed5931a270d883628ccd8412e1e4f56da1b58f8f75fb48092`.

The proposal cannot be implemented as written because its claimed mechanism is
already the retained Round-06 algorithm:

- Round 06 already standardizes each active segment's LOAO marginals, selects
  the sign matching the detached segment advantage, masks the other-direction
  actions at exactly zero, normalizes over that directional support, and uses
  a uniform fallback when the support is tied or negligible.
- The proposed `S > 1e-4` rule only changes Round 06's existing
  `directional_mass > 1e-6` numerical threshold. Threshold tuning was
  explicitly disallowed, and it is not the claimed variance-reduction
  mechanism.
- The proposal says that it "still reduces variance in sparse segments", but
  its formula applies the unchanged Round-06 directional weights whenever
  support is non-zero and the unchanged Round-06 uniform fallback otherwise.
  It therefore defines no shrinkage or other substantive estimator change.
- Its suggested prefix and output labels incorrectly refer to Round 08 even
  though the parent and KL reference must both be retained Round 06.

Launching 56 GPUs for a near-identity threshold ablation would violate the
frontier protocol's meaningful-activation gate. This is a fail-closed repair of
the same single directional-support hypothesis, not a second proposal or a
portfolio search.

The same Qwen model must mechanically repair the proposal into one exact,
operationally distinct support-preserving credit rule. The repair must retain
Round 06's zero mask outside the sign-matched directional support, must not
repeat Round 08's uniform-all-scored-action mixture, and must not amount to
changing only a constant or threshold. It should use already measured signals,
conserve each segment and trajectory advantage exactly, specify deterministic
edge cases and an activation statistic, add no model/scorer calls, and keep
Round 06 as both policy initializer and KL reference at learning rate `1e-6`.

## Failed repair attempts retained for audit

The first reasoning repair was not truncated by an application output cap. It
entered a repetition loop until the native 262,144-token context was exhausted
and emitted no JSON. Its raw response is preserved under
`qwen35_bf16_v2_reasoning_repair/response_attempt_0.txt` with SHA-256
`9e06514c755e5af533783c2803bb06ef1d99a2a9439d8bb4990fe01a16045191`.

The subsequent non-thinking mechanical finalization emitted schema-valid JSON
with SHA-256
`625ad1c4f660c18bf55d42a513ed17efa9541d50a53fa3b423af54859e5e348d`,
but repeated the same `1e-4` threshold-only algorithm verbatim. It is not a
scientifically valid proposal and is never implemented or trained.
