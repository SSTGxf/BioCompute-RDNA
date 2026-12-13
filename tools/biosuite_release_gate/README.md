# BioSuite V1 development — release BLOCKED

This branch begins with BioCompute v0.9.6 (35a8d29293aef12b64d350806f72af17522e351d). BioLLM's original integrated snapshot was 78f84bfadc3af9e26947d7e6e7a818b20a037d73. Both final v0.9.6 CI workflows passed. The authoritative integrated Windows source is not present here. Do not overwrite that local source or existing installation.

## Development milestones (not implemented by this gate)
- v0.9.6: reproduce complete stock path, preserve checkpoint formats and control.
- v0.9.7: rank backward kernels by profiling; implement backward/attention fusion with scalar/reference, masking, dropout and ragged-shape tests.
- v0.9.8: deepen submission replay toward whole-step/optimizer replay, evaluate transfer overlap on supported hardware, reduce checkpoint overhead; preserve finite checks, safe stop and recovery.
- v0.9.9: validate FP32 versus mixed precision, overflow recovery, native generation speed and endurance.
- V1: integrate Sinclair training, evaluation and inference, experimental Yamanaka Studio, original purple UI and independent Control Center. Build a timestamped Windows package; verify clean installation, security/signing status, licensing, updates and rollback. Keep model weights and research inputs external. Yamanaka cohort verification is not intervention validation or YM-001 completion.

## Evidence gate
Run from this directory with Python 3.11 or newer:

    python -m unittest -v
    python check_release.py --template
    python check_release.py PATH_TO_STAGED_RELEASE PATH_TO_EVIDENCE_JSON

Use the supplied template, actual logs, full source snapshot and four x64 Windows executables. Each evidence record has a relative path and SHA-256 digest. Only mark reviewed tests as passed. Require stock RX 5700 XT, matched FP32 controls, unchanged architecture, 100 and 1000 steps, validation delta <= 0.05 and at least 10000 end-to-end tokens/s over 1000 steps. No overclock results. No full-length training without separate approval.

Exit 2 blocks release. Exit 0 checks the structure, hashes and numeric gates only; it does not prove execution, scientific accuracy, log authenticity, hardware safety or code-signature validity. Independent final review is required. No script publishes anything.

The gate's nine synthetic unit tests passed locally. The V1 application, optimizations, executables and physical validation are not complete. No release or tag is authorized by this development commit.
