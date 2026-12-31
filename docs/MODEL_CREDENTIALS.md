# Model credentials and media signing

MAINodes is a ComfyUI node pack. Its media saver signs the exported file with an installation key. A publisher may separately sign a model release. A system provider is a third role. A name on a certificate, a local file name and a user-entered provider do not identify all three.

Existing graphs and headless API calls need no changes. The optional provider field applies to one node. Stored profile preferences are ignored. No registration or separate extension is required. Signing dependencies load on demand. The ordinary saver can work without model records. An unsigned render or a failed metadata write still produces a warning.

## Python integration for cooperating loaders

The standalone model_credentials.py module has no ComfyUI dependency. Use the same module instance as the saver (available as mai_provenance.model_credentials) when integrating. There is no global model registry. No automatic file discovery, model download or external verification request occurs.

1. A publisher prepares a detached binary C2PA manifest bound to the complete final artifact. Review all embedded fields including nested assertions, labels, thumbnails, certificates and references for public disclosure. Authenticate the publisher independently before pinning the SHA-256 of this exact reviewed sidecar. Obtain pins from trusted application configuration, never the workflow, adjacent files or the credential itself. Rotation requires reviewing and updating the pin.
2. Verify at load time using the same stable asset the loader consumes. Guard against in-place replacement and stale cache entries. Verification can read the entire model. Keep this work off the save path. The reader requires a valid data binding and a title. It checks an approved credential digest, not trust-list membership or the authenticity of a publisher display name.
3. Keep successful records on each execution branch. Include only effective patches, including CLIP-only contributions. A fused checkpoint is one derivative. Preserve separate runtime uses, including repeated applications. Pass the branch through the sampler and decode stages. Graph ancestry, cached paths or disconnected inputs do not establish execution.
4. Use only the module instance imported by the saver. Bind records only to a new, final VIDEO object or IMAGE tensor batch with homogeneous inputs. Never mutate a shared cached object, reuse an object across branches or attach a union to a mixed batch. An integration should omit uncertain associations, log a warning on validation failure and continue rendering. Copies and transformations require explicit propagation. Stock ComfyUI does not supply this bridge.

```python
# Integration sketch inside trusted Python code. Variables are supplied by the loader.
mc = mai_provenance.model_credentials
record = mc.verify_model(weight_stream, public_sidecar_bytes,
                         credential_sha256=reviewed_pin, role="adapter")
# After successful application and generation on this branch only
mc.attach(final_video, (*active_base_records, record))
```

Each reviewed credential is limited to 256 KiB and each output to 16 input uses. Roles are base, adapter and derivative. Attached objects must support weak references and attribute assignment. Only pass trusted Python objects. This interface is not a sandbox for other extensions. If ingredient assembly or signing fails, the saver retries media-only signing and reports the omission. Missing inputs are never evidence of a human-made file.

## Reading a signed file

The active media claim records provider_source (declared or unknown), system_source (supplied, workflow_labels or unknown) and optional reported_inputs. Each reported input references an inputTo ingredient by manifest label. Repeated uses can point to one credential. The installation reports participation. A verifier can inspect the nested signatures but needs the model bytes to check their binding afresh. A valid chain does not prove inference, system ownership or the truth of a workflow label. Treat local trust separately from integrity. The custom assertion namespace identifies the schema only.

The manifest excludes workflow JSON and prompts by default. Normal ComfyUI container metadata can still contain them. A passed-through credential is public in full. Use only reviewed credentials. Re-encoding may strip metadata. See [C2PA model guidance](https://spec.c2pa.org/specifications/specifications/2.4/ai-ml/ai_ml.html).

## Shared catalog design (proposal)

A Git repository or Hugging Face dataset could distribute an offline index and public sidecars. No hosted service or synchronization is required by this implementation. Use one reviewed source of truth, a signed release index and a pinned public verification key distributed independently. Ship a known version with a cooperating integration and make updates explicit. Never send the user's filenames, hashes or workflows to an online lookup service automatically.

Keep two digests separate. The SHA-256 of the exact weight file selects candidate records. The SHA-256 of the approved public .c2pa sidecar is the credential_sha256 pin for verify_model. A catalog signature authenticates the catalog maintainer. A third-party release observed by the maintainer should say who recorded the match, the source repository, pinned revision, file and evidence. It must not imply that the upstream creator signed it. Label a cryptographically validated upstream issuer separately. A hash match alone does not name the original author.

For a MiniMax H3 derivative, distinguish the upstream model, the distributor of the particular quantization and the catalog maintainer. Record relationships to parent artifacts only where supported by evidence. Give each quantization its own digest and revision. For sharded checkpoints require the complete signed file list, including the index. Catalog entries without an approved credential can support a source lookup, but cannot supply a validated ingredient through this API. Never turn a component entry into an automatic provider override.


## Reuse and invalidation

The signing boundary checks record roles, references and digests again. A conflicting reattachment makes the shared binding unusable. A tracked tensor version change invalidates evidence. An inference tensor without a readable mutation counter cannot carry reliable records through this binding. Ordinary copies or new wrappers can drop records entirely. For the supported ComfyUI VideoFromComponents class, image, alpha and audio tensor identities and version counters, sample rate and frame rate are checked at lookup. Other VIDEO implementations exposing get_components omit attached evidence without decoding the media. The producer must still keep the output immutable until publication. Direct storage writes and modifications after evidence extraction can escape detection. Do not treat Python object identity as proof of unchanged samples.

The system field lists recognized workflow labels in upstream application order when one order is available. Disabled slots are excluded. Repeated applications can appear more than once. Ambiguous branches or dynamic selectors may yield unknown. Inspect per-pass configuration separately for mixed stages. This is neither a verified release identity nor a substitute for runtime evidence.
