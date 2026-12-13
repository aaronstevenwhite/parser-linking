# Releasing the workspace

The repository root holds the workspace manifest and the shared release workflow. Each member under `packages/` has its own `qvr.toml`, README, changelog, and source tree. The studies under `examples/` use these members from the same checkout.

## Check the source

The pull request and main source jobs run on Linux and macOS. Both install the Quivers commit pinned in `.github/quivers-runtime` and check for exact workspace publication and public read-back. They copy the workspace into a temporary directory and link the packages against the reviewed dependency commits in `.github/qvr-ci.toml`. They build from the resulting locks offline, run the literate tests, and check the synthetic parser fit. The temporary manifests allow the first release to be tested before the workspace members have public package records.

## Publish a GitHub release

1. Set each member's version in its manifest and changelog. Set the workspace version in `.github/qvr-ci.toml`. The workspace release names the four member versions from a single source commit. Set each internal dependency requirement to the version in that release so resolution selects the package verified on the workspace source. For the initial release the workspace and members all use `0.1.0`.
2. Merge the reviewed changes to `main` and wait for both source jobs to pass on that commit. The repository must be public when publication starts so a reader can fetch each package's recorded commit.
3. Create the GitHub environment `package-index`. Add a dedicated app password for `aaronstevenwhite.io` as its `QVR_ATPROTO_APP_PASSWORD` secret. Limit the environment to stable release tags and require review where GitHub makes that setting available.
4. Tag the checked commit with the workspace version, e.g. `v0.1.0`, and publish a stable GitHub release. The read-only job checks the exact tag and external dependency versions and saves the publication plan for the publish job.
5. On approval, the publish job checks the plan digest and publishes the members in dependency order. It checks each version against the live registry before its write. Once all four records are readable, it installs them as a fresh consumer by publisher DID and builds against the pinned records offline. It then checks and writes the workspace records. The read-only verification job checks the resulting public workspace and its members.

The workflow releases into the publisher's repository. Readers install the members by publisher-qualified name. The package index can discover the workspace through its public records.

## Rerun a release

If a run stops after a member has been published, rerun the failed jobs. A record at the expected version can be reused when its source commit, directory, public modules, and dependencies agree with the plan. The workspace publication command reuses an identical workspace release. A conflict at an immutable version requires a new version. Check the final verification job to see whether a fresh consumer can resolve the published workspace.

[Quivers package guide](https://quivers.dev/reference/qvr/packages/)
