# Contributing

Thank you for contributing to Vehicle Energy Management.

## Before opening a change

- Keep research assumptions explicit and separate from validated vehicle facts.
- Do not commit private vehicle data, identifiers, credentials, trained
  checkpoints, generated outputs, or third-party assets without redistribution
  permission.
- Keep source code, comments, commit-facing documentation, and new issue
  templates in English.
- Preserve deterministic train/validation/test boundaries.

## Development workflow

1. Create a Python environment and install the relevant requirements file.
2. Make a focused change.
3. Run:

   ```bash
   python scripts/validate_repository.py
   ```

4. Run the affected module's smoke command from the root README.
5. Update documentation when behavior, paths, schemas, or units change.

## Pull requests

A pull request should include:

- a concise problem and solution description;
- the exact validation or reproduction commands;
- expected and observed results;
- relevant environment versions; and
- a note about data or license impact.

Schema changes must document backward compatibility and update
`data/README.md`. Generated `outputs/` content must not be committed.
