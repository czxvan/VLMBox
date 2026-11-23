# Releasing VLMBox

VLMBox releases are published directly to PyPI from version tags. The workflow runs lint and unit tests, builds the wheel and source distribution once, validates their metadata, and publishes those exact artifacts to PyPI using OIDC Trusted Publishing.

## One-time setup

1. Ensure the repository is https://github.com/czxvan/VLMBox and the intended release commit is pushed to `main`.
2. Keep a GitHub Environment named `pypi` in repository settings. It must have **no required reviewers or other protection rules**; the environment name is part of the PyPI Trusted Publisher identity.
3. On the PyPI account-level Publishing page (https://pypi.org/manage/account/publishing/), configure a Trusted Publisher with:
   - PyPI project name: `vlmbox`
   - Owner: `czxvan`
   - Repository: `VLMBox`
   - Workflow filename: `publish.yml`
   - Environment: `pypi`

The workflow uses OIDC Trusted Publishing. Do not create or store long-lived PyPI API tokens in GitHub Secrets.

## Release procedure

1. Ensure the intended release commit is on `main`, CI is green, and the versions in `pyproject.toml`, `vlmbox/__init__.py` and `uv.lock` match the intended release.
2. Create and push an annotated version tag, for example:

   ```bash
   git tag -a v0.4.0 -m "VLMBox 0.4.0"
   git push origin v0.4.0
   ```

3. The tag triggers the Publish workflow. It checks that the tag matches the project version, runs Ruff and unit tests, builds the wheel and source distribution, and validates the distributions with Twine.
4. The workflow publishes the validated artifacts directly to PyPI.
5. Verify the release:

   ```bash
   uv pip install --upgrade vlmbox
   uv pip show vlmbox
   ```

## Important

- A version already uploaded to PyPI cannot be overwritten. If a release has a packaging defect, fix it and increment the version.
- The PyPI Trusted Publisher must match owner `czxvan`, repository `VLMBox`, workflow `publish.yml`, and Environment `pypi`.
- Keep the `pypi` GitHub Environment, but do not add required reviewers or wait timers; doing so would block automatic publishing.


## 0.4.0

- Add native VLMBox compatibility for legacy remote-code InternVLChat checkpoints,
  including differentiable image preprocessing, generation, hidden-state capture,
  and intervention under Transformers 5.x.
- Pin Transformers to 5.22.2 so VLMBox and downstream projects use the same
  tested runtime rather than a floating 5.x dependency.
- Keep the public VLM.from_pretrained(model_id) API unchanged; legacy InternVL
  compatibility is selected internally from checkpoint metadata.

Upgrade an existing uv project with: uv add 'vlmbox==0.4.0'.

## 0.3.0

- Shared data and callback contracts have explicit modules:
  `from vlmbox.sample import Sample` and `from vlmbox.loss import LossFunction`.
  `Trainer` and `TrainStep` remain in `vlmbox.trainer`.
- Loss callbacks receive native Transformers `ModelOutput` and `BatchFeature`
  objects plus the original samples. Trainer requires `return_dict=True` and
  checks these types; custom processors/models used with Trainer must return
  these native objects. General `VLM.forward()` keeps its native behavior.
- The README demonstrates decoded text through `generate_trace(...,
  decode_text=True).texts`. Standalone examples and the manual source manifest
  have been removed; runnable usage lives in the documentation.

Upgrade an existing uv project with `uv add 'vlmbox>=0.3.0'`.
