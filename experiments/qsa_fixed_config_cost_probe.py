"""Synthetic QSA fixed-topology cost comparison, not a serving change."""
import hashlib, json, math, statistics, sys
from pathlib import Path
import torch
setup, candidate_path, report_path = map(Path, sys.argv[1:4])
assert not report_path.exists()
sha=lambda p:hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
assert sha(setup)=='0128d3827d4be4d4df4d695f4a81de5322c386fdc6c1ba7e78c4745f67655c10'
assert torch.cuda.get_device_capability()==(12,0) and torch.cuda.mem_get_info()[0]>=3*2**30
torch.cuda.set_per_process_memory_fraction(.009)
text=setup.read_text(encoding='utf-8');assert text.count("\nreport={'device':")==1
args=sys.argv[:];sys.argv=[str(setup),str(candidate_path),str(report_path)];ns={'__name__':'qsa_fixed_setup','__file__':str(setup)}
try:exec(compile(text.split("\nreport={'device':",1)[0],str(setup),'exec'),ns)
finally:sys.argv=args
candidate,original=ns['candidate'],ns['original'];dispatch=candidate._select_config
make_context,make_input,call,bits,samples,allocation=(ns[k] for k in ('make_context','make_input','call','bits','samples','allocation'))
torch.set_float32_matmul_precision('highest')
# Compare already-supported numerical topology shapes; do not modify source files.
configs={'fixed33':(64,8,33),'fixed8':(64,8,8),'fixed4':(64,2,4),'fixed2':(64,2,2)}
report={'device':torch.cuda.get_device_name(),'source_sha256':ns['BASE_SHA'],'candidate_sha256':ns['CANDIDATE_SHA'],'setup_sha256':sha(setup),'configs':configs,'rows':[],'scope':'synthetic selected BF16 K/V only; shared idle device; no production selection made'}
def save():
 p=report_path.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,allow_nan=False));p.replace(report_path)
def select(config):
 block,warps,splits=config
 def fixed(rows,kv,prefill,cols,is_fp8=False):
  assert not is_fp8
  tiles=(cols+block-1)//block
  return block,warps,tiles,min(splits,tiles)
 candidate._select_config=fixed

def ref(ctx,data,length):
 k,v,table,_,_=ctx;args,kw,target=data
 selected=args[3][target];selected=selected[selected>=0].long();ratio=ns['RATIO']
 ids=(selected[:,None]*ratio+torch.arange(ratio,device='cuda')).flatten();tail=torch.arange((length//ratio)*ratio,length,device='cuda');ids=torch.cat([ids,tail]);pages=torch.tensor(table[0],device='cuda')
 kk=k[pages].reshape(-1,ns['KV'],ns['DIM']).index_select(0,ids).float().repeat_interleave(ns['H']//ns['KV'],dim=1)
 vv=v[pages].reshape(-1,ns['KV'],ns['DIM']).index_select(0,ids).float().repeat_interleave(ns['H']//ns['KV'],dim=1)
 q=args[0][target].float();g=kw['output_gate'][target].float();score=torch.einsum('hd,shd->hs',q,kk)/math.sqrt(ns['DIM'])
 return torch.einsum('hs,shd->hd',score.softmax(-1),vv)*g.sigmoid()
try:
 with torch.inference_mode():
  for length in (63,1089,4097):
   ctx=make_context(length);single=make_input(ctx,length,1,False);refs={}
   for label,config in configs.items():
    select(config);refs[label]=call(candidate,single,True).clone();torch.cuda.synchronize()
   for prefill,counts in ((True,(1,32,128) if length==63 else (1,32,128,256)),(False,(4,))):
    for n in counts:
     data=make_input(ctx,length,n,prefill);target=data[2];expected=ref(ctx,data,length)
     candidate._select_config=dispatch
     baseline=call(candidate,data,False);orig=call(original,data,False);torch.cuda.synchronize();assert bits(baseline,orig)
     for _ in range(3):call(candidate,data,False)
     torch.cuda.synchronize();baseline_us=statistics.median(samples(data,False,10) for _ in range(3));baseline_peak=allocation(data,False)
     for label,config in configs.items():
      select(config);out=call(candidate,data,True);torch.cuda.synchronize();repeat=call(candidate,data,True)
      target_out=out[target:target+1];rel=float(torch.linalg.vector_norm(target_out[0].float()-expected)/torch.linalg.vector_norm(expected).clamp_min(1e-12));exact=bits(target_out,refs[label]);repeat_ok=bits(out,repeat)
      for _ in range(3):call(candidate,data,True)
      torch.cuda.synchronize();us=statistics.median(samples(data,True,10) for _ in range(3));peak=allocation(data,True)
      row={'context':length,'mode':'prefill' if prefill else 'decode','query_rows':n,'config':label,'exact_target':exact,'exact_repeat':repeat_ok,'finite':bool(torch.isfinite(out).all()),'reference_rel_l2':rel,'latency_us':us,'peak_increment_bytes':peak,'baseline_latency_us':baseline_us,'baseline_peak_increment_bytes':baseline_peak,'ratio':us/baseline_us}
      report['rows'].append(row);save();del out,repeat,target_out
     del data,baseline,orig
   del ctx,single,refs
finally:candidate._select_config=dispatch
report['installed_source_unchanged']=sha(original.__file__)==ns['BASE_SHA'];report['peak_process_allocated_bytes']=torch.cuda.max_memory_allocated();report['summary']={}
for label in configs:
 rows=[r for r in report['rows'] if r['config']==label];pf=[r for r in rows if r['mode']=='prefill'];de=[r for r in rows if r['mode']=='decode'];summary={'n':len(rows),'exact':sum(r['exact_target'] and r['exact_repeat'] and r['finite'] for r in rows),'max_reference_rel_l2':max(r['reference_rel_l2'] for r in rows),'max_peak_mib':max(r['peak_increment_bytes']/2**20 for r in rows),'prefill_median_ratio':statistics.median(r['ratio'] for r in pf),'prefill_max_ratio':max(r['ratio'] for r in pf),'decode_median_ratio':statistics.median(r['ratio'] for r in de)};report['summary'][label]=summary;print('FIXED_CONFIG',label,json.dumps(summary),flush=True)
save();print('FIXED_CONFIG_DONE',len(report['rows']),report['installed_source_unchanged'],flush=True)
