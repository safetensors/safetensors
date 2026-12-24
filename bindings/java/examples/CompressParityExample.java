import ai.huggingface.safetensors.SafeTensors;
import ai.huggingface.safetensors.compress.CompressedTensors;
import ai.huggingface.safetensors.acceleration.FastSafeLoader;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.javacpp.FloatPointer;
import java.nio.file.*;
import java.util.*;

public class CompressParityExample {
  static float[] toF32(Tensor t){ Tensor f=t.contiguous().to(ScalarType.Float); float[] o=new float[(int)f.numel()]; new FloatPointer(f.data_ptr()).get(o,0,o.length); return o; }
  static byte[] readRaw(String p) throws Exception { return Files.readAllBytes(Path.of(p)); }
  static float[] rawF32(String p) throws Exception { byte[] b=readRaw(p); float[] o=new float[b.length/4]; for(int i=0;i<o.length;i++) o[i]=Float.intBitsToFloat((b[4*i]&0xff)|((b[4*i+1]&0xff)<<8)|((b[4*i+2]&0xff)<<16)|((b[4*i+3]&0xff)<<24)); return o; }
  static void check(String name, float[] a, float[] b){
    if(a.length!=b.length){ System.out.println(name+" LEN FAIL java="+a.length+" py="+b.length+"  FAIL"); return; }
    int bad=0; float max=0; int first=-1;
    for(int i=0;i<a.length;i++){ if(Float.floatToRawIntBits(a[i])!=Float.floatToRawIntBits(b[i])){ bad++; if(first<0)first=i; max=Math.max(max,Math.abs(a[i]-b[i])); } }
    System.out.printf("%s bitExact=%s mismatches=%d/%d maxAbsDiff=%g first=%d java=%s py=%s%n", name, bad==0?"YES":"NO", bad, a.length, max, first, first>=0?Float.toString(a[first]):"-", first>=0?Float.toString(b[first]):"-");
  }
  static String shape(Tensor t){ StringBuilder sb=new StringBuilder(); for(int i=0;i<t.dim();i++){ if(i>0)sb.append('x'); sb.append(t.size(i)); } return sb.toString(); }
  public static void main(String[] args) throws Exception {
    String dir="/tmp/ct_golden/";
    String[] cases={"pack4_asym_g32","pack4_sym_channel","pack8_sym_g128","nvfp4","mxfp4","mxfp6","mxfp8","fp8_e4m3","int8_channel"};
    // 1) DEQUANTIZE parity: Java dequantize(Python file) vs Python deq raw (as f32)
    for(String c: cases){
      Path f=Path.of(dir+c+".safetensors");
      Map<String,String> meta = SafeTensors.readMetadata(f).metadata;
      Map<String,Tensor> raw = SafeTensors.loadFile(f,false); // transpiled, avoids fast loader dtype issues? will also test fast below
      Map<String,Tensor> deq = CompressedTensors.dequantize(raw, meta);
      System.out.println("== deq "+c+" keys="+deq.keySet()+" metaFmt="+(meta.get("quantization_config")!=null?meta.get("quantization_config").substring(0,Math.min(120,meta.get("quantization_config").length())):"-"));
      float[] gold = rawF32(dir+c+"_deq.raw");
      for(Map.Entry<String,Tensor> e: deq.entrySet()){
        System.out.println("   "+e.getKey()+" shape="+shape(e.getValue())+" dtype="+e.getValue().scalar_type());
        check("  deq:"+c+":"+e.getKey(), toF32(e.getValue()), gold);
      }
    }
    // 2) COMPRESS parity: Java compress(W) vs Python compressed tensors (bitwise per tensor)
    byte[] wb=readRaw("/tmp/W.raw"); float[] wf=new float[wb.length/4]; for(int i=0;i<wf.length;i++) wf[i]=Float.intBitsToFloat((wb[4*i]&0xff)|((wb[4*i+1]&0xff)<<8)|((wb[4*i+2]&0xff)<<16)|((wb[4*i+3]&0xff)<<24));
    Tensor W = torch.from_blob(new FloatPointer(wf), new long[]{16,128}, new org.bytedeco.pytorch.TensorOptions(ScalarType.Float)).clone();
    // helper schemes mirroring gen_golden
    Object[][] tests = new Object[][]{
      {"pack4_asym_g32", CompressedTensors.QuantArgs.of(4,"int"), CompressedTensors.FORMAT_PACK},
      {"pack4_sym_channel", CompressedTensors.QuantArgs.of(4,"int"), CompressedTensors.FORMAT_PACK},
      {"pack8_sym_g128", CompressedTensors.QuantArgs.of(8,"int"), CompressedTensors.FORMAT_PACK},
      {"nvfp4", CompressedTensors.QuantArgs.of(4,"float"), CompressedTensors.FORMAT_NVFP4},
      {"mxfp4", CompressedTensors.QuantArgs.of(4,"float"), CompressedTensors.FORMAT_MXFP4},
      {"mxfp6", CompressedTensors.QuantArgs.of(6,"float"), CompressedTensors.FORMAT_MXFP6},
      {"mxfp8", CompressedTensors.QuantArgs.of(8,"float"), CompressedTensors.FORMAT_MXFP8},
      {"fp8_e4m3", CompressedTensors.QuantArgs.of(8,"float"), CompressedTensors.FORMAT_FLOAT_QUANTIZED},
      {"int8_channel", CompressedTensors.QuantArgs.of(8,"int"), CompressedTensors.FORMAT_INT_QUANTIZED},
    };
    for(Object[] tt: tests){
      String c=(String)tt[0]; CompressedTensors.QuantArgs a=(CompressedTensors.QuantArgs)tt[1]; String fmt=(String)tt[2];
      // configure per case
      switch(c){
        case "pack4_asym_g32": a.groupSize=32; a.symmetric=false; a.scaleDtype=ScalarType.BFloat16; break;
        case "pack4_sym_channel": a.groupSize=-1; a.strategy=null; a.symmetric=true; break;
        case "pack8_sym_g128": a.groupSize=128; a.symmetric=true; break;
        case "nvfp4": a.groupSize=16; a.scaleDtype=ScalarType.Float8_e4m3fn; break;
        case "mxfp4": a.groupSize=32; a.scaleDtype=ScalarType.Byte; break;
        case "mxfp6": a.groupSize=32; a.scaleDtype=ScalarType.Byte; break;
        case "mxfp8": a.groupSize=32; a.scaleDtype=ScalarType.Byte; break;
        case "fp8_e4m3": a.strategy="tensor"; a.symmetric=true; a.scaleDtype=ScalarType.Float; break;
        case "int8_channel": a.groupSize=-1; a.strategy=null; a.symmetric=true; break;
      }
      if(!c.equals("fp8_e4m3")) a.strategy=null;
      a.normalize();
      CompressedTensors.QuantScheme s=new CompressedTensors.QuantScheme(); s.weights=a; s.format=fmt;
      Map<String,Tensor> dense=new LinkedHashMap<>(); dense.put("weight", W);
      Map<String,Tensor> jc=null;
      try{ jc=CompressedTensors.compress(dense,s); }catch(Throwable ex){ System.out.println("== compress "+c+" EX "+ex); ex.printStackTrace(System.out); continue; }
      Path pf=Path.of(dir+c+".safetensors");
      Map<String,Tensor> pc=SafeTensors.loadFile(pf,false);
      System.out.println("== compress "+c+" javaKeys="+jc.keySet()+" pyKeys="+pc.keySet());
      for(Map.Entry<String,Tensor> e: pc.entrySet()){
        Tensor jt=jc.get(e.getKey());
        if(jt==null){ System.out.println("   MISSING java "+e.getKey()); continue; }
        boolean shapeEq=shape(jt).equals(shape(e.getValue()));
        float[] jf=toF32(jt), pf2=toF32(e.getValue());
        // for integer tensors toF32 loses? values <2^24 exact for int32? packed int32 may exceed. Use raw bytes compare instead if int
        System.out.println("   "+e.getKey()+" shapeEq="+shapeEq+" javaShape="+shape(jt)+" pyShape="+shape(e.getValue())+" javaDtype="+jt.scalar_type()+" pyDtype="+e.getValue().scalar_type());
        check("    cmp:"+c+":"+e.getKey(), jf, pf2);
      }
      for(String k: jc.keySet()) if(!pc.containsKey(k)) System.out.println("   EXTRA java "+k+" shape="+shape(jc.get(k))+" dtype="+jc.get(k).scalar_type());
      // config json
      String jj=CompressedTensors.quantizationConfigJson(s,fmt);
      Map<String,String> pmeta=SafeTensors.readMetadata(pf).metadata;
      System.out.println("   configJson equal="+(jj.equals(pmeta.get("quantization_config"))));
      if(!jj.equals(pmeta.get("quantization_config"))){ System.out.println("    JAVA: "+jj); System.out.println("    PY  : "+pmeta.get("quantization_config")); }
    }
    // 3) loadFile fast vs transpiled on Qwen + golden
    System.out.println("== loadFileFast smoke ==");
    try{
      Map<String,Tensor> a1=SafeTensors.loadFile(Path.of(dir+"pack4_asym_g32.safetensors")); // default fast=true, 8 threads
      Map<String,Tensor> a2=SafeTensors.loadFile(Path.of(dir+"pack4_asym_g32.safetensors"), false);
      Map<String,Tensor> a3=SafeTensors.loadFileFast(Path.of(dir+"pack4_asym_g32.safetensors"));
      Map<String,Tensor> a4=SafeTensors.loadFileFast(Path.of(dir+"pack4_asym_g32.safetensors"),4);
      System.out.println("fast default keys="+a1.keySet()+" transpiled="+a2.keySet()+" fast8="+a3.size()+" fast4="+a4.size());
      for(String k: a2.keySet()) check("loadFast:"+k, toF32(a1.get(k)), toF32(a2.get(k)));
    }catch(Throwable ex){ System.out.println("loadFast EX "+ex); ex.printStackTrace(System.out); }
    // 4) size report
    System.out.println("== sizes (bf16 orig=4096 data bytes) ==");
    for(String c: cases){ Path f=Path.of(dir+c+".safetensors"); System.out.println(c+" fileBytes="+Files.size(f)); }
  }
}
