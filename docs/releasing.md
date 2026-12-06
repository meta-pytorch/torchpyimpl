# Releases

The `Publish` workflow (`.github/workflows/publish.yaml`) builds torchpyimpl
and publishes it to [PyPI](https://pypi.org/project/torchpyimpl/). The workflow
uses PyPI trusted publishing and does not need a PyPI API token.

## Versions

`version.txt` contains the version of the next release. A release tag is the
letter `v` and that version, for example `v0.1.0`. The workflow stops if the
tag and `version.txt` do not agree.

A build that does not come from a tag push gets a development version, for
example `0.1.0.dev20261205120000`. The suffix is the UTC time of the build.

## Workflow events

| Event | Version | Publish destination |
|---|---|---|
| Pull request that changes the workflow, `pyproject.toml` or `version.txt` | Development | None |
| Manual run (`workflow_dispatch`) | Development | TestPyPI |
| Push of a `v*` tag | Release | PyPI |

The build job builds the sdist and the wheel with `uv build`. It examines the
package metadata with `twine check --strict`. Then it installs the wheel and
PyTorch nightly in a clean virtual environment, and imports the package.

## Dependencies

torchpyimpl needs a PyTorch nightly build. PyPI does not have PyTorch nightly
builds, and PyPI does not accept dependencies with a direct URL. Users must
install PyTorch nightly before they install torchpyimpl. The README shows the
commands.

## One-time setup

Do these steps one time, before the first release. You must be an admin of the
GitHub repository.

1. On GitHub, open **Settings > Environments**.
2. Create the environment `testpypi`.
3. Create the environment `pypi`.
4. For `pypi`, add the maintainers as required reviewers.
5. For `pypi`, add a deployment tag rule that accepts only tags that match `v*`.
6. On pypi.org, open **Your projects > Publishing**.
7. Add a pending trusted publisher with the values in the table below and the
   environment `pypi`.
8. On test.pypi.org, add a pending trusted publisher with the same values and
   the environment `testpypi`.

| Field | Value |
|---|---|
| PyPI project name | `torchpyimpl` |
| Owner | `meta-pytorch` |
| Repository name | `torchpyimpl` |
| Workflow name | `publish.yaml` |

A pending trusted publisher does not reserve the project name. The first
successful upload creates the project. After the first release, add the other
maintainers to the project on pypi.org.

## Do a test release on TestPyPI

1. On GitHub, open **Actions > Publish**.
2. Click **Run workflow**.
3. Select the branch.
4. Click the green **Run workflow** button.
5. Make sure that the job `Publish to TestPyPI` completes.
6. Install the build in a new virtual environment:

   ```bash
   pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu132
   pip install --pre torchpyimpl \
     --index-url https://test.pypi.org/simple/ \
     --extra-index-url https://pypi.org/simple/
   ```

## Make a release

1. Make sure that `version.txt` contains the release version.
2. In `CHANGELOG.md`, move the entries from `Unreleased` to a new section for
   the version.
3. Merge these changes into `main` with a pull request.
4. Tag the merge commit:

   ```bash
   git tag -a v0.1.0 -m "torchpyimpl 0.1.0"
   ```

5. Push the tag:

   ```bash
   git push origin v0.1.0
   ```

6. On GitHub, approve the deployment to the `pypi` environment.
7. Make sure that the new version is on
   [pypi.org/project/torchpyimpl](https://pypi.org/project/torchpyimpl/).
8. Increase the version in `version.txt` for the next release.

You cannot upload a version to PyPI again. This is also true after you delete
the version. If a release has a problem, fix it and release a new version.
