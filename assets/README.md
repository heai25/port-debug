# `background.png` — provenance

The app's window background. It is built into the app binary
(`include_bytes!("../assets/background.png")` in `src/app.rs`), so a portable
copy of the folder keeps the same picture.

## What this file is

- 900 x 900 PNG, 793,158 bytes.
- SHA-256: `5F5822CA2907A9D7425CA7CD547C487755BF682EF06469FFBB89915244B5A64F`
- Original artwork produced for this project. It is not extracted from, derived
  from, or a recording of any shipped game, and it contains no game content.

## Embedded provenance (C2PA)

The PNG carries a C2PA content-credentials manifest. It stays embedded in the
committed file, and is readable with any C2PA reader (e.g. `c2pa-tools`,
`contentauth` validators, or Adobe Content Credentials). The manifest states:

- Claim generator: `Anthropic Files` version `1.0.0`, C2PA spec version `2.4.0`.
- Instance ID: `urn:c2pa:6d1aaf6e-f493-46c9-93b1-efa27a04a34a`.
- Signature issuer: `Anthropic, PBC`, signer `Anthropic Claude Content Signing`,
  chain anchored at `Anthropic Content Credentials Root CA`.
- Actions assertion (`c2pa.actions.v2`): software agent `Claude`, action
  `provided`, origin confidence `unknown`, description: "Claude provided this
  file at the request of a user and may have created or modified the file
  contents."
- An ingredient assertion (`c2pa.ingredient.v3`) is present, so the manifest
  records an input the file was built from.

Read plainly: the file is AI-assisted artwork issued by Anthropic, and the
manifest is a signed statement of that origin. The manifest records **provenance,
not a license** — it does not grant usage terms. The manifest carries no explicit
license statement, so this repository makes no license claim on the asset beyond
shipping it as the app background.

If you redistribute this project, keep the PNG unmodified: the embedded
signature breaks if the bytes change, and the digest above is the check.
