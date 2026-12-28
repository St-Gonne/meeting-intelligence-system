# Dependency security

The current requirements address earlier Torch, Transformers and Filelock
advisories. Qwen uses Torch 2.14.0. The shared Whisper environment uses the
matched WhisperMLX 4.0.0, Torch 2.15.0, TorchAudio 2.11.1, TorchVision 0.29.2
and TorchCodec 0.17.0 versions, with the WhisperMLX-required pyannote update.
Both environments pin Transformers 5.25.0, Hugging Face Hub 2.4.0,
Tokenizers 0.23.3 and Filelock 4.3.0.

[Issue #15](https://github.com/St-Gonne/meeting-intelligence-system/issues/15)
tracks validation and default-branch alert closure. Keep the full runtime
warning until remaining alerts have been reviewed. Use new environments and
trusted model assets. Qwen uses the shared Whisper runtime for alignment
and diarization.

## 28 December 2026 dependency review

- All three runtime lists pin Transformers 5.25.0, the first patched release
  for [GHSA-p9cj-vqc4-6qf6](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6).
  The [October root graph submission](https://github.com/St-Gonne/meeting-intelligence-system/actions/runs/39766444908)
  also indexed the Qwen file at 5.17.0. The [December update](https://github.com/St-Gonne/meeting-intelligence-system/actions/runs/51899350362)
  refreshed the app directories only. Recheck the root graph after merging.
  Run `python scripts/test_public.py test_transcription_pins` to catch an
  older pin or a mismatch between the direct Qwen list and its snapshot.
- The Whisper snapshot contains Pillow 13.0.0. The
  [ImageMath advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)
  lists no patched release as of this review. No direct ImageMath calls were
  found in the application. Indirect use through dependencies remains unverified.
  Keep the alert open and validate a patched release in a separate environment
  when available.

## Apple Silicon validation

Both requirement sets installed into separate macOS arm64 / Python 3.11
environments and passed `pip check`. With cached models, the Qwen and
WhisperMLX paths each transcribed the same 3.4-second
[public speech fixture](https://docs.pytorch.org/audio/2.8.0/tutorials/audio_io_tutorial.html),
aligned nine words, produced one anonymous speaker label, and exported the
transcript. All 13 speaker-turn tests passed against the installed Whisper stack,
including the upstream writer integration tests. This run used an English
single-speaker clip. A real-call workflow and multilingual and multi-speaker
accuracy still need separate validation.

## November baseline

### Compatible maintenance

The security-updated baseline requirements retain the existing ML core versions
and update Certifi, Filelock, Pip, Setuptools and urllib3 in both environments;
msgpack in Qwen; and aiohttp, Lightning/PyTorch Lightning, Mako, multidict, NLTK
and Pillow in Whisper. The complete tightly coupled OpenTelemetry family moves
to 1.45.2 / 0.66b2. New required companion packages and yarl 1.25.1 are pinned.

Certifi is 2026.10.23, newer than the advisory's first patched release. These files
are derived from the September working snapshots, not exact installed-environment
freezes. No installed production environment is changed by editing them.

### Earlier Torch and Transformers blocker

[Issue #15](https://github.com/St-Gonne/meeting-intelligence-system/issues/15)
tracked the remaining advisories. WhisperMLX 3.12.2 and 3.14.0
both required Torch `~=2.8.0`, TorchAudio `~=2.8.0` and TorchVision
`~=0.23.0`. Current open Torch advisories require releases beyond that constraint.
The Whisper environment's Transformers 4.57.6 also had open advisories.

Dependabot PR #14 proposes a major Torch/Transformers upgrade while leaving old
TorchAudio/TorchVision and Hub/tokenizers pins. Updating only OpenTelemetry API
also conflicts with its pinned SDK. That grouped proposal must not be merged as
an ordinary security patch. The advisories observed at that time primarily affected the Whisper pins.

Do not force incompatible versions with `--no-deps`, dismiss the remaining alerts
as false positives, load untrusted model artifacts, or describe a Qwen-only
transcription choice as avoiding this blocker. A maintained compatible upstream
combination or a scoped replacement needs independent validation first.

Dependabot PR #17 also moves Whisper's Torch outside its existing audio and
vision constraints, and rolls Qwen's Transformers back from 5.17.0 to 5.9.0.
Its grouped changes are unsuitable for routine maintenance.

### November validation and limits

The installation and integration results below concern the 6 November baseline only.

- Both complete updated requirement lists passed pip `--dry-run --ignore-installed`
  resolution on Apple Silicon / Python 3.11.15. Resolution is not installation.
- All 25 changed/new pins were installed into a disposable library overlay;
  smoke checks use the unchanged installed ML core. This does not establish a
  clean full installation, model quality or real-audio inference. All 13 upstream
  speaker-assignment/export synthetic tests passed with this overlay.
- Required synthetic macOS/Linux CI and the source publication guard must pass
  before merging. They do not install or exercise these ML runtimes.
- Recheck live Dependabot alerts after the default branch updates. Keep any
  unresolved alerts open; advisory counts and package availability can change.

Before recommending full setup, resolve issue #15, install into new Apple Silicon
Python 3.11 environments, check dependencies/imports and speaker integration, then
conduct a separately authorized short real-audio trial. Preserve existing apps,
models, recordings and account configuration throughout.

Primary metadata: [WhisperMLX 3.12.2](https://pypi.org/pypi/whispermlx/3.12.2/json),
[WhisperMLX 3.14.0](https://pypi.org/pypi/whispermlx/3.14.0/json),
[OpenTelemetry SDK 1.45.2](https://pypi.org/pypi/opentelemetry-sdk/1.45.2/json).
