# Chapter 6 enriched all-degree C3/C4 cover

This directory stores the audited 478-leaf source artifact and the immutable
certificate replay used by the L60-L200 low-tensor transport checker.

Legacy enriched source artifact:

```text
chapter6_all_degree_c34_cover_enriched_v3.jsonl.gz
certificate id:
  chapter6-all-degree-c34-cover-v3-prefix200-shared4-enriched
records: 478
failed records: 0
uncompressed bytes: 739382
```

SHA-256:

```text
uncompressed:
  9f2e27f4f74f092249f7b6230d034412a5a4735789499bb94387b8f8021b731e
compressed:
  ce14bccca77ea41f09015a38e38c7e85ee673f6545b1625a70c3e90f8a7c8b98
```

This v3 artifact predates the current checkpoint metadata contract. It is an
immutable migration source, not a resumable checkpoint and not a certificate
that the current checker accepts directly.

Frozen replay artifact:

```text
chapter6_all_degree_c34_transport_replay_v4.jsonl.gz
certificate id:
  chapter6-all-degree-c34-cover-v4-prefix200-shared4-replay
records: 478
failed records: 0
checkpoint schema version: 1
precision bits: 128
run fingerprint:
  54b529f8c24989a1a53c6ab0dd64422d2fc694605058002f0cc6337090edd535
```

SHA-256:

```text
uncompressed:
  3c6e732548195e9c5cd48c24b7ccdd6a9dbb1f3fac158bc6ba741c9be2230eec
compressed:
  d1a4d42c6749d7205a6aa8f4834900ef763ff73dd58e56a34dbf3af5fbb12df4
```

Every v4 record binds the source artifact hashes, exact source key, run
fingerprint, schema version, precision, angular degrees, targets, and enriched
response values. Rebuild it deterministically with:

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/build_chapter6_wlc_transport_cover_replay.py
```

The L60-L200 checker verifies both v4 hashes and all 478 records without
opening a writable checkpoint:

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_l60_l200_low_tensor_transport.py --mode full
```

All `.gz` files here are replay-only. Resumable calculations must use a
separate uncompressed JSONL checkpoint.
