# Bundled probe banks (`dials/_probes/`)

Small (~13 KB per axis) hypothesis probe banks used by the Dial Rack's **profile wheel** and **Dial editor (✎)**.

`dials/analysis.py` checks `ComfyUI/models/loras/dials/_probes/` first so local custom banks override the bundled copy,
and falls back to this folder when a user does not have `_probes/` installed under `models/loras/dials/`.

## Included banks

- **`h3-probes-v1.json`** + 14 `h3p_*.safetensors` axes (MiniMax H3 post-`token_refiner`, 18 prompt pairs each, debias on, `nuisance_dims=3`).

## License note

- The JSON manifests and docs are under the repository's license.
- The `h3p_*.safetensors` vectors are Model Derivatives of MiniMax H3 and are subject to the MiniMax H3 Community License Agreement (Powered by MiniMax H3).
