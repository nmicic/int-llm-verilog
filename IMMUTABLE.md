# Immutable reference policy

`MANIFEST.sha256` is the authoritative inventory of immutable model and oracle
data for this release. It covers the checkpoints, packed images, reference
sources and transcripts, malformed/corrupt fixtures, and expected byte streams.

Implementation work must not edit a manifested file. Documentation,
constraints, RTL, simulations, tests, and tools are deliberately excluded:
they evolve through ordinary Git review and test coverage rather than hashes
embedded in the code that verifies them.

A manifested file may change only for an intentional reference regeneration.
Such a change must:

1. identify the pinned upstream source and exact regeneration command;
2. regenerate all dependent fixtures and expected outputs;
3. update `MANIFEST.sha256` in lexical path order;
4. pass the structural and round-trip bootstrap checks; and
5. explain the reason and old/new hashes in the handoff or release note.

Adding an eligible immutable artifact without adding it to the manifest is an
error. Removing one from the manifest without removing the artifact is also an
error. The manifest provides drift detection; the reviewed Git commit is its
trust root.
