"""Read-only BioSuite V1 evidence gate. Does not build, train, install, sign or publish."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

BASELINE = {"BioLLM": "78f84bfadc3af9e26947d7e6e7a818b20a037d73", "BioCompute-RDNA": "35a8d29293aef12b64d350806f72af17522e351d"}
EXES = ("BioSuite.exe", "BioLLM.exe", "BioCompute-Control-Center.exe", "biocompute_apex_v2.exe")
STAGES = ("v0.9.6_stock_regression", "v0.9.7_backward_attention", "v0.9.8_submission_checkpoint", "v0.9.9_precision_inference_endurance", "sinclair_training_resume_inference", "sinclair_evaluation", "yamanaka_studio_truthful_status", "windows_packaged_ui", "clean_install", "update_rollback", "security_review", "license_review")
MODEL = {"parameters": 54419200, "layers": 10, "heads": 10, "width": 640, "vocabulary": 8000, "context": 128, "batch": 8}


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def is_pe64(path):
    with path.open('rb') as f:
        if f.read(2) != b'MZ': return False
        f.seek(60)
        offset = f.read(4)
        if len(offset) != 4: return False
        f.seek(struct.unpack('<I', offset)[0])
        header = f.read(26)
        return (len(header) == 26 and header[:4] == b'PE\0\0' and
                struct.unpack_from('<H', header, 4)[0] == 0x8664 and
                struct.unpack_from('<H', header, 24)[0] == 0x20b)


def check(root, manifest):
    errors = []
    def require(condition, label):
        if not condition: errors.append(label)
    def record(value, label, pe=False):
        if not isinstance(value, dict):
            errors.append(label + ': missing evidence record'); return
        try:
            p = (root / value['path']).resolve()
            if not p.is_relative_to(root) or not p.is_file():
                raise ValueError('missing or outside release directory')
            if p.stat().st_size == 0: raise ValueError('empty file')
            if sha256(p) != value.get('sha256'): raise ValueError('SHA-256 mismatch')
            if pe and not is_pe64(p): raise ValueError('not an x64 PE executable')
        except (KeyError, TypeError, ValueError, OSError) as e:
            errors.append(label + ': ' + str(e))
    require(manifest.get('version') == '1.0.0', 'Expected V1.0.0 candidate')
    require(manifest.get('base_revisions') == BASELINE, 'Record original integrated snapshot revisions')
    require(manifest.get('local_source_preserved') is True, 'Operator must attest local integration was preserved')
    record(manifest.get('source_snapshot'), 'Complete final source snapshot')
    require(manifest.get('model') == MODEL, 'Sinclair baseline architecture/workload mismatch')
    assets = manifest.get('executables', {})
    for name in EXES:
        r = assets.get(name)
        if isinstance(r, dict): require(Path(r.get('path', '')).name == name, name + ': filename mismatch')
        record(r, name, pe=True)
    for stage in STAGES:
        item = manifest.get('stages', {}).get(stage, {})
        require(item.get('passed') is True, stage + ': not passed')
        record(item.get('evidence'), stage + ' evidence')
    runs = manifest.get('stock_runs', {})
    for n in (100, 1000):
        r = runs.get(str(n), {})
        tag = f'{n}-step stock run'
        require(r.get('steps') == n, tag + ': wrong step count')
        require(r.get('tokens') == n * 1024, tag + ': wrong token count')
        require(r.get('stock_attested') is True, tag + ': missing factory settings attestation')
        require(r.get('gpu_profile') == 'rdna1_rx5700xt' and r.get('rdna4') is False, tag + ': GPU profile mismatch')
        require(r.get('precision') == 'fp32', tag + ': official comparison must be FP32')
        require(r.get('matched_control') is True, tag + ': missing matched stock control')
        require(r.get('same_corpus_schedule_seed_checkpoint_interval') is True, tag + ': missing workload parity')
        require(r.get('thermal_review_passed') is True, tag + ': missing thermal review')
        require(r.get('resume_passed') is True, tag + ': checkpoint recovery not passed')
        require(r.get('unexpected_fallback') is False, tag + ': fallback not excluded')
        delta = r.get('validation_loss_delta')
        require(type(delta) in (float, int) and math.isfinite(delta) and abs(delta) <= .05, tag + ': loss parity gate failed')
        wall = r.get('end_to_end_seconds')
        training = r.get('training_seconds')
        good_wall = type(wall) in (float, int) and math.isfinite(wall) and wall > 0
        require(good_wall and type(training) in (float, int) and math.isfinite(training) and 0 < training <= wall, tag + ': invalid timing')
        if n == 1000:
            require(good_wall and n * 1024 / wall >= 10000, tag + ': 10,000 end-to-end tokens/s target not met')
        record(r.get('candidate_log'), tag + ' candidate log')
        record(r.get('control_log'), tag + ' control log')
    require(manifest.get('reviewer_approved') is True, 'Final human review not approved')
    return errors


def template():
    return {'version':'1.0.0','base_revisions':BASELINE,'local_source_preserved':False,'model':MODEL,'source_snapshot':{},'executables':{k:{} for k in EXES},'stages':{k:{'passed':False,'evidence':{}} for k in STAGES},'stock_runs':{str(n):{'steps':n,'tokens':1024*n,'stock_attested':False,'gpu_profile':'rdna1_rx5700xt','rdna4':False,'precision':'fp32','matched_control':False,'same_corpus_schedule_seed_checkpoint_interval':False,'thermal_review_passed':False,'resume_passed':False,'unexpected_fallback':None,'validation_loss_delta':None,'training_seconds':None,'end_to_end_seconds':None,'candidate_log':{},'control_log':{}} for n in (100,1000)},'reviewer_approved':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?')
    p.add_argument('manifest',type=Path,nargs='?')
    p.add_argument('--template',action='store_true')
    a=p.parse_args()
    if a.template:
        print(json.dumps(template(),indent=2)); return 0
    if not a.root or not a.manifest: p.error('root and manifest required')
    try:
        errors=check(a.root.resolve(),json.loads(a.manifest.read_text(encoding='utf-8-sig')))
    except (OSError,ValueError,TypeError,AttributeError) as e:
        errors=['Invalid release evidence: '+str(e)]
    print(json.dumps({'status':'BLOCKED' if errors else 'EVIDENCE_CHECKS_PASS_PENDING_PUBLISH_DECISION','blockers':errors,'limitations':'Checks file hashes, PE headers, declared evidence and numeric gates only. Cannot authenticate claims or independently verify execution, safety, signatures or scientific validity.'},indent=2))
    return 2 if errors else 0

if __name__=='__main__': sys.exit(main())
