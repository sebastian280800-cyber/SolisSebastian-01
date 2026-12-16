# Research-code release checklist

This checklist is for authorized, original research software. No original manuscript source or patient data is stored in this folder.

Before releasing an unpublished pipeline:

- Confirm the original version and provenance, individual contributions, collaborator approval, institutional rules, third-party licenses, and any journal restrictions.
- Create a local review copy; do not copy an entire research directory into a public repository.
- Inventory scripts, dependencies, inputs, outputs, and external tools. Remove credentials, tokens, absolute local paths, patient identifiers, confidential data, unpublished results and unapproved materials.
- Replace clinical inputs with synthetic fixtures or appropriately licensed public data. Document data source, license, version, and any transformations.
- Record configuration, environment and deterministic seeds. Add known-answer tests and compare with independently authorized reference behavior.
- Document differences from the research implementation. Keep non-public files out of Git history, including commits on temporary branches.
- Obtain explicit approval before public release. A passing software test does not substitute for approval or scientific validation.

Suggested public structure: README, src, tests, examples, requirements, and reproducibility manifest. Do not assign a license to third-party or jointly owned code without the necessary rights.
