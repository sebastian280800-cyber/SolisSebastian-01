# Original research software intake — local only

No original research source is included. Do not upload an entire research folder.

1. Select only source files you have permission to inspect. Keep the original research directory unchanged.
2. Create a private inventory outside Git repositories using the local utility. Example with illustrative filenames (replace them with the actual names):
   
   ```bash
   python tools/inventory_original.py ~/Desktop/RESEARCH_PROJECT analysis.py figures.py --output ~/Desktop/private_review_manifest.json
   ```

   This hashes explicit source files without running them or copying their contents. The manifest contains filenames and hashes: it is not automatically safe to share. It refuses to overwrite an existing manifest or write inside a Git worktree.
3. Review the selected source code and notebook outputs locally for credentials, patient information, hard-coded paths, unpublished findings, collaborator-owned material, license obligations and institution-specific restrictions. The inventory is not a de-identification or security scanner.
4. Obtain required approvals and specify which sanitized excerpts or modules can be shared. Separate code review from publication. Do not publish patient-level datasets, unpublished results or restricted atlases.
5. Build a minimal synthetic example, dependency specification, configuration interface and known-answer tests for each approved module. Document author contributions and AI assistance accurately.
6. Compare the sanitized implementation against authorized reference behavior before release. Keep a change log and obtain explicit release approval.

For review, provide the smallest approved source-only selection rather than the entire directory. Do not include private manifests unless their contents have also been reviewed.
