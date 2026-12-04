# VoxNexus English 24M: offline FP32 ONNX

This submission evaluates a single Zipformer2/RNN-T model with full-context
offline decoding, modified beam search (4 active paths), blank penalty 0, no
external LM, no ensemble and no combined decoding passes. Only offline results
are submitted.

- Model: [VoxNexus-ASR-en-24M-v1](https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1).
  Evaluated weight revision: `3cba5130733e322232590b03c31762eb635064a8`.
- Parameters: **24,281,699** total (0.024281699B); 23,505,287 inference parameters.
- Language: English (1). Encoder: Zipformer2. Decoder: RNN-T transducer.
- Model license: [VoxNexus ASR Community License 1.0](https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1/blob/main/LICENSE).
  The model is publicly listed with automatic access gating. Accept its terms
  with the account whose `HF_TOKEN` is supplied as a Job secret. Images contain
  evaluation software; weights are downloaded at the fixed revision at runtime.
- Evaluation code follows the repository's Apache-2.0 license; the model's custom
  community license is separate.
- [Model card](https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1/blob/e1d9967bd91d61003b23021df1e7a55d2f6aca5e/README.md).
  A complete training-data breakdown is not disclosed; independent absence of
  benchmark contamination has not been established.
- Organization accounts: [X](https://x.com/VoxNexusAI),
  [LinkedIn](https://www.linkedin.com/company/voxnexus-ai/posts/).

## Public results

All nine full public test splits used one H200 per ASR Job. The accepted outputs
contain 71,184 prepared rows, 101 official-reference exclusions and zero recorded
inference errors. Earnings22's 341 chunks are scored as six calls by the official
scorer. Private-set scores and streaming scores are outside this submission.

| Dataset | WER% | RTFx | Prepared rows | Actual batch range |
|---|---:|---:|---:|---|
| voice_code_bench | 8.15 | 154.1576 | 300 | 3–19 |
| ami_cleaned | 10.96 | 344.0930 | 7715 | 31–256 |
| earnings22_cleaned_aa_chunked | 9.76 | 267.7727 | 341 | 60–196 |
| gigaspeech_cleaned | 8.46 | 361.7456 | 18757 | 69–256 |
| voxpopuli_cleaned_aa | 3.37 | 369.2245 | 628 | 72–256 |
| spgispeech | 3.57 | 361.0338 | 39341 | 173–256 |
| urgent2024 | 15.54 | 340.6077 | 1000 | 232–256 |
| urgent2024_clean | 7.59 | 339.7036 | 1000 | 232–256 |
| monsoon_en_in | 4.52 | 325.7753 | 2102 | 54–256 |

Default public-seven macro WER: **8.025714285714285% (8.03%)**. VoiceCodeBench and
URGENT clean are separate extras. VoiceCodeBench CTEM: **69.23076923076923%**
(1026/1482 entities, 300 recordings), using the official Qwen3.8-27B BF16 judge
at `8c0b3d30f3ae96f5c7f774de704bf0ada83e422a`.

`RESULTS.csv` and `RESULTS.json` (schema version 2) are **provenance summaries**,
not official ingestion schemas. `summaries/` contains the official-format public
and extra tables, model metadata, and the accepted VoiceCodeBench summary
structure. Its private artifact locations are omitted. Raw manifests and judge
responses are retained for scoped reviewer access; no private bucket is named.

## Protocol and batching

`protocol.json` pins weights, all dataset revisions and the unmodified official
loader/normalizer/scorer at `cea6c491699709041dcc16da057133857c439ff9`.
Audio stays complete and ordered. Fixed synthetic warmup is excluded from timing;
stream setup, feature extraction and decoding are included. The CUDA/ORT default
math configuration is retained.

The evaluated request upper bound is **batch_size=256**, using ordered
`length_safe` subgroups to respect frontend and attention tensor-index limits as
well as memory constraints. It is an evaluated configuration, **not proof of the
maximum possible H200 batch**. We request maintainer acceptance of this fixed
upper-bound configuration as an exception to the maximum-batch guideline; that
checklist item remains unfulfilled until accepted or separately validated.

Two source variants preserve the evaluated dataset grouping in `protocol.json`.
The current runners differ from evaluated runners only in documentation and
diagnostic labels. `evaluated_runner_sha256` identifies the source of reported
scores; `packaged_runner_sha256` identifies current code. Workers and protocol
checks verify the current source. These hashes must not be interchanged. The
current packaging has not produced a new measured GPU result.

## Build and reproduce

Use a Python 3.12+ virtual environment with both `python` and `python3` selecting
that same environment, Bash, and a model-authorized HF account. Install:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r voxnexus/requirements.txt
bash voxnexus/submit_jobs.sh --dry-run
```

The offline dry run checks packaged hashes, both exact disjoint dataset groups,
all nine splits, the Dockerfile SHA and payload size. It needs no token and makes
no network request. It does not check the Python environment or registry access.
`--dry-run --check-online` additionally reads identity/model/bucket metadata; it
does not test bucket writes, image pulls or create Jobs. Full runs check both
Python commands and official helper dependencies before submitting ASR.

Build the Docker image from this directory's context, publish it to a registry
that HF Jobs can pull from, and record its actual registry digest:

```bash
docker build --platform linux/amd64 -f voxnexus/Dockerfile \
  -t ghcr.io/YOUR-ORG/voxnexus-offline:release voxnexus
docker push ghcr.io/YOUR-ORG/voxnexus-offline:release
docker inspect --format='{{index .RepoDigests 0}}' ghcr.io/YOUR-ORG/voxnexus-offline:release
```

Set `VOXNEXUS_IMAGE` to the returned `registry/repository@sha256:...` value.
The digest is the **binary image identity**; `protocol.image.dockerfile_sha256`
identifies build instructions and cannot substitute for it. Binary digests are
recorded in the run receipt and RUN-SUMMARY. A caller-owned Docker Space can
instead supply `--image hf.co/spaces/YOUR-ACCOUNT/YOUR-SPACE`; copy this build
context and set `sdk: docker` in that Space's README. Such an unpinned reference
is mutable and is explicitly recorded as lacking an immutable digest.

For a local container smoke check, explicitly run the image with its runtime
command (this downloads gated weights but reads no benchmark datasets):

```bash
docker run --rm --gpus all -e HF_TOKEN "$VOXNEXUS_IMAGE" \
  python3 /app/run_eval.py --mode offline --provider cuda --smoke_test
```

To explicitly start a fresh **paid** ASR Job and separate official BF16 CTEM Job:

```bash
export HF_TOKEN=...   # Secret; do not commit.
export RESULTS_BUCKET=your-account/your-results-bucket
export ORG_NAME=your-org   # Optional; token owner by default.
export VOXNEXUS_RUN_DIR="$PWD/voxnexus/results/run-01"
bash voxnexus/submit_jobs.sh --image "$VOXNEXUS_IMAGE"
```

Keep the same environment/image/run directory to resume saved Job observation.
Transient network/429/5xx status errors receive bounded retries; permanent errors
print the receipt, Job ID and recovery command. Saved or uncertain submissions
are never automatically replaced. Missing/failed ASR splits stop before CTEM.
The default includes both stages; `VCB_SCORING=0` skips CTEM. Eight-hour Job
timeouts are infrastructure limits, not runtime or price estimates.
