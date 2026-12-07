# Publishing a release

Pull requests build a wheel and source distribution, validate their PyPI metadata and test both installs. Download the `distributions` artifact from the **Release distributions** check to inspect the candidate.

For the first PyPI release, sign in to the account that should own the project and add a **pending GitHub publisher**. Use project `multilingual-normalizer`, owner `araabovyan`, repository `multilingual-normalizer`, workflow filename `release.yml` and environment `pypi`. PyPI creates the project on the first successful upload. [PyPI setup](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)

After merging the reviewed release changes, push the version tag on the approved main commit, for example `v0.1.0`. Pushing that tag starts publication. The workflow builds from the tag, checks that the installed version matches it, publishes to PyPI using GitHub's short-lived credentials, and attaches those same two files to the GitHub release with the notes in `docs/releases/v0.1.0.md`. It publishes an existing draft for the tag when present. If only the GitHub step fails, rerun the failed jobs in that run to reuse the verified distributions.
