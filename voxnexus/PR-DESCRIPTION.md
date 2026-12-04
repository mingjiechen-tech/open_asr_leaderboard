## Description

Add the single-model VoxNexus English 24M full-context offline FP32 ONNX
evaluation, reproducible sources, a caller-buildable Dockerfile and accepted
public results. Default seven-split macro WER is 8.025714285714285% (8.03%).
VoiceCodeBench is reported separately: WER 8.15%, RTFx 154.1576 and official
BF16 CTEM 69.23076923076923% (1026/1482 entities, 300 recordings).

The 24,281,699-parameter Zipformer2/RNN-T uses modified beam search, 4 active
paths, blank penalty 0, no external LM and no ensemble. The fixed model is
publicly listed with automatic access gating and a custom Community License;
the evaluation software follows this repository's Apache-2.0 license.

## Reproduce

See `voxnexus/README.md` for a Python 3.12+ environment, Docker build context,
caller-supplied image digest, paid HF Jobs commands and the offline `--dry-run`.
The official data loader, normalizer, scorer and BF16 judge are pinned and
unmodified. `RESULTS.*` are provenance summaries; `summaries/` provides the
official-format tables and VoiceCodeBench summary structure.

## Batch guideline exception requested

The reported configuration uses request upper bound `batch_size=256` and
ordered length-safe subgroups for full-context frontend/attention tensor-index
and memory constraints. The maximum possible H200 batch has not been proven.
Please consider accepting this evaluated fixed upper bound as an exception;
the maximum-batch checklist item is intentionally not marked complete.

## Validation and limits

Current source hashes are separate from evaluated source hashes. CPU checks
cover protocol/source integrity, official scoring summaries, argument rejection,
environment checks and Job-state retry behavior. No new GPU score or private-set
score is claimed. Training data is not fully disclosed and independent absence
of benchmark contamination has not been established.

Organization contacts: https://x.com/VoxNexusAI and
https://www.linkedin.com/company/voxnexus-ai/posts/.
