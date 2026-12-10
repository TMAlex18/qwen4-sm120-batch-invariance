"""Cross-config correctness on synthetic QSA tensors, without model execution.

Reuse the hash-pinned setup and reference function from the multi-page probe.
This test compares the same logical final query in prefill and decode modes.
"""
from pathlib import Path
import hashlib
import sys
import json
import torch

setup_path, candidate_path, report_path = map(Path, sys.argv[1:4])
assert not report_path.exists()
assert hashlib.file_digest(setup_path.open('rb'), 'sha256').hexdigest() == '43cb0a123c4524e3a150e1a7c2949b2ee40f38c2078ab40b00c374b7b4213694'
assert torch.cuda.get_device_capability() == (12, 0)
assert torch.cuda.mem_get_info()[0] >= 3 * 2**30
# Keep the allocation small enough not to displace the already-loaded service.
torch.cuda.set_per_process_memory_fraction(.009)
text = setup_path.read_text(encoding='utf-8')
assert text.count("\nreport={'device':") == 1
prefix = text.split("\nreport={'device':", 1)[0]
old_argv = sys.argv[:]
sys.argv = [str(setup_path), str(candidate_path), str(report_path)]
ns = {'__name__': 'qsa_cross_config_setup', '__file__': str(setup_path)}
try:
    exec(compile(prefix, str(setup_path), 'exec'), ns)
finally:
    sys.argv = old_argv
run, bits, reference, error = (ns[k] for k in ('run', 'bits', 'reference', 'error'))
original, candidate = ns['original'], ns['candidate']
rows = []
conditions = [('single0',[0],False,False),('single1',[1],False,False),('single2',[2],False,False),('single3',[3],False,False),('mixed',[0,1,2,3],False,False),('reverse',[3,2,1,0],False,False),('relocation',[0,1,2,3],True,False),('changed_other_kv',[0,1,2,3],False,True),('duplicate_long',[3,3,3,3],False,False)]
with torch.inference_mode():
    for mode, mod, bi in [('original',original,False),('candidate_off',candidate,False),('candidate_on',candidate,True)]:
        for name, order, relocate, alter in conditions:
            pre,p_cfg = run(mod,bi,order,True,relocate,alter)
            dec,d_cfg = run(mod,bi,order,False,relocate,alter)
            for j,i in enumerate(order):
                if alter and i != 0:
                    continue
                a,b = pre[j][-1:],dec[j]
                ref = reference(i,ns['ROWS'][i]-1)
                rows.append(dict(mode=mode,condition=name,request=i,prefill_config=p_cfg,decode_config=d_cfg,exact_bits=bits(a,b),prefill_ref=error(a[0],ref),decode_ref=error(b[0],ref)))
report={'device':torch.cuda.get_device_name(),'source_sha256':ns['BASE_SHA'],'candidate_sha256':ns['CANDIDATE_SHA'],'lengths':ns['LENS'],'memory_cap_fraction':.009,'reference':'independent FP32 attention on selected logical tokens','rows':rows}
for mode in ('original','candidate_off','candidate_on'):
    subset=[x for x in rows if x['mode']==mode]
    summary={'n':len(subset),'exact':sum(x['exact_bits'] for x in subset),'max_ref_rel_l2':max(x[k]['rel_l2'] for x in subset for k in ('prefill_ref','decode_ref'))}
    print('CROSS_CONFIG',mode,json.dumps(summary),flush=True)
report['installed_source_unchanged']=ns['sha'](original.__file__)==ns['BASE_SHA']
assert report['installed_source_unchanged']
report['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
report_path.write_text(json.dumps(report,indent=2,allow_nan=False))
print('CROSS_CONFIG_DONE',len(rows),flush=True)
