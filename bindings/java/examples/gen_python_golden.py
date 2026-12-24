import torch, json, os
from safetensors.torch import save_file
from compressed_tensors.quantization import QuantizationScheme, QuantizationArgs
from compressed_tensors.quantization.quant_config import QuantizationConfig
from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
from compressed_tensors.compressors.nvfp4.base import NVFP4PackedCompressor
from compressed_tensors.compressors.mxfp4.base import MXFP4PackedCompressor
from compressed_tensors.compressors.mxfp6.base import MXFP6PackedCompressor
from compressed_tensors.compressors.mxfp8.base import MXFP8QuantizationCompressor
from compressed_tensors.compressors.naive_quantized.base import NaiveQuantizationCompressor
from compressed_tensors.quantization.utils import calculate_qparams, generate_gparam
from compressed_tensors.quantization.quant_args import FP8_E4M3_DATA, FP4_E2M1_DATA

os.makedirs("/tmp/ct_golden", exist_ok=True)
torch.manual_seed(7)
W=torch.randn(16,128)*0.37
W.numpy().tofile("/tmp/W.raw")

def qcfg(scheme):
    qc=QuantizationConfig(config_groups={"group_0":scheme}, format=scheme.format.value if hasattr(scheme.format,'value') else str(scheme.format), quantization_status="compressed")
    return qc.model_dump_json()

def save_case(name, comp, scheme, deq_weight):
    meta={"format":"pt","quantization_config":qcfg(scheme)}
    save_file({k:v.contiguous() for k,v in comp.items()}, f"/tmp/ct_golden/{name}.safetensors", metadata=meta)
    deq_weight.contiguous().float().numpy().tofile(f"/tmp/ct_golden/{name}_deq.raw")
    print(name, {k:(list(v.shape),str(v.dtype)) for k,v in comp.items()}, "deq", deq_weight.dtype, deq_weight.shape)

# pack asym group32
args=QuantizationArgs(num_bits=4,type="int",symmetric=False,group_size=32,scale_dtype="bfloat16")
wg=W.reshape(16,4,32); sc,zp=calculate_qparams(wg.amin(-1),wg.amax(-1),args); sc=sc.to(torch.bfloat16); zp=zp.to(torch.int8)
scheme=QuantizationScheme(targets=["Linear"],weights=args,format="pack-quantized")
comp=PackedQuantizationCompressor.compress({"weight":W.clone(),"weight_scale":sc,"weight_zero_point":zp},scheme)
dec=PackedQuantizationCompressor.decompress(comp,scheme)
save_case("pack4_asym_g32",comp,scheme,dec["weight"])

# pack sym channel int4
args2=QuantizationArgs(num_bits=4,type="int",symmetric=True,group_size=-1)
mins=W.amin(dim=-1,keepdim=True); maxs=W.amax(dim=-1,keepdim=True)
# calculate_qparams expects shapes; channel scale shape (16,1)
sc2,zp2=calculate_qparams(W.amin(-1),W.amax(-1),args2)  # shape (16,)
sc2=sc2.reshape(16,1)
scheme2=QuantizationScheme(targets=["Linear"],weights=args2,format="pack-quantized")
comp2=PackedQuantizationCompressor.compress({"weight":W.clone(),"weight_scale":sc2},scheme2)
dec2=PackedQuantizationCompressor.decompress(comp2,scheme2)
save_case("pack4_sym_channel",comp2,scheme2,dec2["weight"])

# pack sym tensor int8? naive int8 tensor-group? Use pack int8 group128 sym
args3=QuantizationArgs(num_bits=8,type="int",symmetric=True,group_size=128)
wg=W.reshape(16,1,128); sc3,_=calculate_qparams(wg.amin(-1),wg.amax(-1),args3)
scheme3=QuantizationScheme(targets=["Linear"],weights=args3,format="pack-quantized")
comp3=PackedQuantizationCompressor.compress({"weight":W.clone(),"weight_scale":sc3},scheme3)
dec3=PackedQuantizationCompressor.decompress(comp3,scheme3)
save_case("pack8_sym_g128",comp3,scheme3,dec3["weight"])

# NVFP4
a4=QuantizationArgs(num_bits=4,type="float",group_size=16,scale_dtype="float8_e4m3fn")
gs=generate_gparam(W.amin(),W.amax(),scale_data=FP8_E4M3_DATA,quant_data=FP4_E2M1_DATA)
wg4=W.reshape(16,8,16); s4,_=calculate_qparams(wg4.amin(-1),wg4.amax(-1),a4,global_scale=gs)
scheme4=QuantizationScheme(targets=["Linear"],weights=a4,format="nvfp4-pack-quantized")
c4=NVFP4PackedCompressor.compress({"weight":W.clone(),"weight_scale":s4,"weight_global_scale":gs},scheme4)
d4=NVFP4PackedCompressor.decompress(c4,scheme4)
save_case("nvfp4",c4,scheme4,d4["weight"])

# MXFP4 group32 uint8 scales
am=QuantizationArgs(num_bits=4,type="float",group_size=32,scale_dtype="uint8")
wgm=W.reshape(16,4,32); sm,_=calculate_qparams(wgm.amin(-1),wgm.amax(-1),am)
print("mx sm",sm.dtype,sm.shape,sm.flatten()[:4])
schemeM=QuantizationScheme(targets=["Linear"],weights=am,format="mxfp4-pack-quantized")
cm=MXFP4PackedCompressor.compress({"weight":W.clone(),"weight_scale":sm},schemeM)
dm=MXFP4PackedCompressor.decompress(cm,schemeM)
save_case("mxfp4",cm,schemeM,dm["weight"])

# MXFP6
a6=QuantizationArgs(num_bits=6,type="float",group_size=32,scale_dtype="uint8")
wgm=W.reshape(16,4,32); s6,_=calculate_qparams(wgm.amin(-1),wgm.amax(-1),a6)
scheme6=QuantizationScheme(targets=["Linear"],weights=a6,format="mxfp6-pack-quantized")
c6=MXFP6PackedCompressor.compress({"weight":W.clone(),"weight_scale":s6},scheme6)
d6=MXFP6PackedCompressor.decompress(c6,scheme6)
save_case("mxfp6",c6,scheme6,d6["weight"])

# MXFP8
a8m=QuantizationArgs(num_bits=8,type="float",group_size=32,scale_dtype="uint8")
s8m,_=calculate_qparams(wgm.amin(-1),wgm.amax(-1),a8m)
scheme8m=QuantizationScheme(targets=["Linear"],weights=a8m,format="mxfp8-quantized")
c8m=MXFP8QuantizationCompressor.compress({"weight":W.clone(),"weight_scale":s8m},scheme8m)
d8m=MXFP8QuantizationCompressor.decompress(c8m,scheme8m)
save_case("mxfp8",c8m,scheme8m,d8m["weight"])

# FP8 E4M3 naive tensor
a8=QuantizationArgs(num_bits=8,type="float",strategy="tensor",symmetric=True,scale_dtype="float32")
s8,_=calculate_qparams(W.amin(),W.amax(),a8); s8=s8.float()
scheme8=QuantizationScheme(targets=["Linear"],weights=a8,format="float-quantized")
c8=NaiveQuantizationCompressor.compress({"weight":W.clone(),"weight_scale":s8},scheme8)
d8=NaiveQuantizationCompressor.decompress(c8,scheme8)
save_case("fp8_e4m3",c8,scheme8,d8["weight"])

# naive int8 channel
ai=QuantizationArgs(num_bits=8,type="int",symmetric=True,group_size=-1)
sci,_=calculate_qparams(W.amin(-1),W.amax(-1),ai); sci=sci.reshape(16,1)
schemeI=QuantizationScheme(targets=["Linear"],weights=ai,format="int-quantized")
# naive compress needs input_activations for int-quantized can_compress not relevant direct call
ci=NaiveQuantizationCompressor.compress({"weight":W.clone(),"weight_scale":sci},schemeI)
di=NaiveQuantizationCompressor.decompress(ci,schemeI)
save_case("int8_channel",ci,schemeI,di["weight"])

print("sizes")
import glob
for f in sorted(glob.glob("/tmp/ct_golden/*.safetensors")): print(f, os.path.getsize(f))
print("orig bf16 bytes", W.numel()*2)
