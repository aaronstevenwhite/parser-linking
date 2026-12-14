# Releasing a version

A workspace release associates the four member packages with one Git commit and
one workspace record. Each member keeps its own version in its `qvr.toml`; the
workspace version is set in `.github/qvr-ci.toml`.

## What runs before a release?

On a pull request and on each push to `main`, the source job runs on Linux and
macOS with the released Quivers named in `.github/actions/setup-qvr/action.yml`.
It checks that each member's module list agrees with its literate files and
that the package links of each member stay inside its directory. It runs the
Python checks in `checks/`, then copies the workspace into a temporary
directory. There it links the members to each other and to the official grammar
packages at the commits in `.github/qvr-ci.toml`, locks and builds the workspace
offline, and runs every literate test, the proof examples, and the two
simulation examples. The path overrides exist only in that copy, so the
repository's manifests continue to name their published dependencies. The
recording benchmarks are not part of this job; the
[replication guide](examples/recordings/REPRODUCE.md) gives their commands.

## What happens when I publish a GitHub release?

1. Set each changed member's version and changelog, and set the workspace
   `version` in `.github/qvr-ci.toml`. Each member version must satisfy the
   requirements of the members that depend on it. While `exact_members = true`,
   every member record must pin the release commit; remove that setting to let a later
   release reuse a member version whose directory has the same Git tree.
2. Merge the change to `main` as one squashed commit and wait for both source
   jobs to pass on it. Publication refuses a commit whose source jobs did not
   pass, and it refuses a private repository, since readers fetch each member
   from the recorded commit.
3. Tag that commit `vMAJOR.MINOR.PATCH` with the annotation
   `Parser linking MAJOR.MINOR.PATCH`, and publish a stable GitHub release of
   the tag with the same title. Attach the two derived predictor archives,
   which `python -m examples.recordings.reproduce fetch` downloads from the
   release:

   ```sh
   gh release create v0.1.0 --verify-tag --title "Parser linking 0.1.0" \
     --notes-file NOTES.md \
     examples/recordings/benchmark_data/data/parser-linking-predictors.zip \
     examples/recordings/neural/anchor_data/data/parser-linking-anchor-predictors.zip
   ```

   Attach the archives whose digests `examples/recordings/reproduce.py` and the
   two data locks record, and check them first with `shasum -a 256`.
4. The planning job checks the tag, the event commit, the source jobs, and the
   dependency versions in the public registry, and saves a publication plan.
   Inspect it, then approve the `package-index` deployment in GitHub Actions.
5. The publishing job checks the plan's digest and publishes the members in
   dependency order, checking each version against the live registry before
   writing it. When all four records are readable, it installs them by
   publisher DID in a fresh project and builds against the pinned records
   offline. It then writes the workspace record. The verification job checks
   the public workspace and its members from a fresh project.

If a run stops after a member has been published, rerun the failed jobs. A
record at the expected version is reused when its source tree, public modules,
and dependencies agree with the plan, and an identical workspace release is
reused in the same way. A conflict at a published version requires a new
version.

## Which credential does GitHub need?

Create `QVR_ATPROTO_APP_PASSWORD` as a **secret** in the `package-index`
environment, holding a dedicated app password for the publishing account named
by `QVR_ATPROTO_IDENTIFIER` in the workflow. In the environment settings,
require a maintainer's review and allow only version tags. The publishing step
is the only step that receives the password, and the default workflow token
stays read-only. The QVR documentation describes
[how publication and grants work](https://quivers.dev/reference/qvr/packages/#publish-and-grant-a-name).
