# Releasing the workspace

The first workspace release associates four independently versioned packages with one Git commit. We use the root workspace manifest to select the members and each member's `qvr.toml` to identify the version to register.

## Check the source

The pull request and main source jobs run on Linux and macOS. Both install the Quivers commit pinned in `.github/quivers-runtime` and check that the CLI exposes the publication and read-back commands. They copy the workspace into a temporary directory and link the packages against the reviewed dependency commits in `.github/qvr-ci.toml`. They build from the resulting locks offline, run the literate tests, and check the synthetic parser fit. The empirical pool scores come from the separate benchmark commands in the recording examples. The temporary manifests allow the first release to be tested before the workspace members have public package records.

## Publish a GitHub release

1. Update each changed member's manifest version and changelog and set the workspace version in `.github/qvr-ci.toml`. Each selected member version must satisfy the requirements of the other members that depend on it. For the first release, the workspace and all members use `0.1.0` and `exact_members = true` requires their records to pin the same source commit. For later releases, remove `exact_members` to reuse a member's published version when its directory has the same Git tree.
2. Merge the reviewed changes to `main` and wait for both source jobs to pass on that commit. The repository must be public when publication starts so a reader can fetch each package's recorded commit.
3. In the GitHub environment `package-index`, add a dedicated app password for `aaronstevenwhite.io` as its `QVR_ATPROTO_APP_PASSWORD` secret. Limit the environment to stable release tags and require review where GitHub makes that setting available.
4. Tag the checked commit with the workspace version, e.g. `v0.1.0`, and publish a stable GitHub release. The read-only job checks the exact tag and external dependency versions and saves the publication plan for the publish job.
5. The publish job checks the plan digest and publishes the members in dependency order. It checks each version against the live registry before its write. Once all four records are readable, it installs them as a fresh consumer by publisher DID and builds against the pinned records offline. It then checks and writes the workspace records. The read-only verification job checks the resulting public workspace and its members.

The workflow releases into the publisher's repository. Readers install the members by publisher-qualified name. The package index can discover the workspace through its public records.

## Rerun a release

If a run stops after a member has been published, rerun the failed jobs. A record at the expected version can be reused when its source tree, public modules, and dependencies agree with the plan. The workspace publication command reuses an identical workspace release. A conflict at an immutable version requires a new version. Check the final verification job to see whether a fresh consumer can resolve the published workspace.

[Quivers package guide](https://quivers.dev/reference/qvr/packages/)
