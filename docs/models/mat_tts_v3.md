# Mat-TTS v3

The native `mat_tts_v3` loader is built when `MAT_TTS_ORT_INCLUDE` points to
ONNX Runtime C++ headers. For a custom build include `mat_tts_v3` in
`AUDIOCPP_MODELS`. The CLI and server use the same loader. On Windows put
the matching onnxruntime.dll beside the executable. No Python is needed.

Use a local package directory with config.json, weights/int8.safetensors,
weights/vocos_ru.safetensors, weights/voice_prior_gmm.npz, RUAccent v2
ruaccent/homograph_small and ruaccent/stress_small, and
voxceleb_CAM++_LM.onnx for cloning. Reference: matreek/mat-tts-v3
221edba97e34718eef57f7ed257f6c8002f7acfe. Code: Apache-2.0; weights:
OpenRAIL, not bundled or automatically downloaded.

```sh
audiocpp_cli --task tts --family mat_tts_v3 --model /path/to/package --backend cpu --threads 4 --text "На воротах висел замок. На холме стоял старый замок." --request-option seed=42 --out speech.wav
```

For POST /v1/audio/speech select the loaded model. The model takes six
scalar request options: seed (nonnegative, default 42), gender (any,
female, male), emotion (neutral), style (normal), prev_text (preceding
Russian text), ref_mode (auto, speaker_only, always_ref). See the model
spec for all emotion and style choices. Clone requires speaker audio.
Streaming emits one 24 kHz mono chunk per sentence; PCM16 encoding and
SSE framing belong to the server, not the model session.

With ENGINE_BUILD_MODEL_TESTS enabled, mat_tts_v3_server_probe checks
request keys, the cancellation flag, phoneme IDs and CTC numerics and
shapes without weights. To exercise CPU generation, also link the family
and set MAT_TTS_V3_PACKAGE to the package directory. This adds cancellation
after the first chunk, retry, final audio comparison, seed checks and
timings. TTFA and RTF measure the warm session, not HTTP latency.
Neither mode tests HTTP transport or establishes intelligibility.

## Verifying a Studio server build

Use a clean checkout of the intended **full commit SHA** and a new build
directory. Configure with `-DAUDIOCPP_MODEL_SET=full`,
`-DMAT_TTS_ORT_INCLUDE=/absolute/path/to/ort/include` and
`-DMAT_TTS_SERVER_BACKEND=cuda -DENGINE_ENABLE_CUDA=ON` for Windows
x64 CUDA, or `cpu` and CUDA off for Windows CPU. Build the Release
`audiocpp_server` target. The macOS workflow pins the official ORT 1.19.2
arm64 SDK by SHA-256 and uses its matching headers and library. The 1.20.1
dylib requires macOS 13.3, above the 13.0 target. The server uses Metal; **Mat-TTS
itself must use CPU on macOS**, not Metal. ORT runs the frontend, not
the native CUDA acoustic model.

Stage a flat ZIP (Windows) or tar.gz (macOS) in an empty directory:
the server, build directory's `mat-server.txt`, matching ORT
(`onnxruntime.dll` or `libonnxruntime.dylib`), required runtime libraries
as regular files, LICENSE, LICENSE-onnxruntime and ThirdPartyNotices.txt.
Keep all model packages separate. Record SHA-256 of the original build
executable and SDK library **before** staging. Keep the build JSON and
hashes on a trusted channel separate from the archive.

```sh
python -I -B tests/mat_tts_v3/package_check.py --self-test
python -I -B tests/mat_tts_v3/package_check.py server.zip \
  --platform windows --arch x64 --backend cuda --source-sha "$COMMIT" \
  --executable-sha256 "$EXE_SHA256" --ort-sha256 "$ORT_SHA256"
```

For macOS use `--platform macos --arch arm64 --backend metal`. The checker
reads members without extraction. Build metadata is a declaration, not
proof of provenance or runtime capability. Reject any mismatch, including
the returned archive SHA-256 against the trusted build record. Never use
hashes taken from the candidate package as trusted inputs.

Only then unpack that same archive to a new empty directory on the target
host. Run from there with no developer libraries on PATH; on macOS set
`DYLD_LIBRARY_PATH="$PWD"` for the bare ORT dlopen name. Check:

1. `audiocpp_server --version` matches the intended version. Start that
   executable with the separate local package and explicit backend. Check
   the loaded ORT path is inside the clean directory, not a system copy.
2. GET `/health`: record actual `health_git`, require a nonempty matching
   Git revision (the build embeds a short SHA), and verify the requested
   backend is available and selected. Reject CPU substitution for CUDA.
3. GET `/v1/models`: record actual `family` = `mat_tts_v3`; check TTS,
   clone and all six request options above against the spec.
4. POST `/v1/audio/speech` with the Russian example above, then clone with
   a consenting speaker's 3–10 s reference. Check non-silent 24 kHz mono
   audio and listen to both. Record failures separately; missing ORT,
   revision, backend or skipped probes do not qualify a release.
