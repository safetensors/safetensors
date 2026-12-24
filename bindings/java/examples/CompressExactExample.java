import ai.huggingface.safetensors.SafeTensors;
import ai.huggingface.safetensors.compress.CompressedTensors;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.javacpp.FloatPointer;
import java.nio.file.*;
import java.util.*;
public class CompressExactExample {
  static int[] ints(Tensor t){ Tensor c=t.contiguous().reshape(new long[]{-1}); int[] o=new int[(int)c.numel()]; new org.bytedeco.javacpp.IntPointer(c.data_ptr()).get(o,0,o.length); return o; }
  public static void main(String[] a) throws Exception {
    byte[] wb=Files.readAllBytes(Path.of("/tmp/W.raw")); float[] wf=new float[wb.length/4];
    for(int i=0;i<wf.length;i++) wf[i]=Float.intBitsToFloat((wb[4*i]&0xff)|((wb[4*i+1]&0xff)<<8)|((wb[4*i+2]&0xff)<<16)|((wb[4*i+3]&0xff)<<24));
    Tensor W=torch.from_blob(new FloatPointer(wf), new long[]{16,128}, new org.bytedeco.pytorch.TensorOptions(ScalarType.Float)).clone();
    Object[][] tests={{"pack4_asym_g32",4},{ "pack4_sym_channel",4},{"pack8_sym_g128",8}};
    for(Object[] tt: tests){
      String c=(String)tt[0]; int bits=(int)tt[1];
      CompressedTensors.QuantArgs qa=CompressedTensors.QuantArgs.of(bits,"int");
      if(c.equals("pack4_asym_g32")){qa.groupSize=32;qa.strategy=null;qa.symmetric=false;qa.scaleDtype=ScalarType.BFloat16;}
      if(c.equals("pack4_sym_channel")){qa.groupSize=-1;qa.strategy=null;qa.symmetric=true;}
      if(c.equals("pack8_sym_g128")){qa.groupSize=128;qa.strategy=null;qa.symmetric=true;}
      qa.normalize();
      CompressedTensors.QuantScheme s=new CompressedTensors.QuantScheme(); s.weights=qa; s.format=CompressedTensors.FORMAT_PACK;
      Map<String,Tensor> dense=new LinkedHashMap<>(); dense.put("weight",W);
      Map<String,Tensor> jc=CompressedTensors.compress(dense,s);
      Map<String,Tensor> pc=SafeTensors.loadFile(Path.of("/tmp/ct_golden/"+c+".safetensors"),false);
      for(String k: new String[]{"weight_packed","weight_zero_point"}){
        if(!pc.containsKey(k)) continue;
        int[] j=ints(jc.get(k)), p=ints(pc.get(k));
        int bad=0; for(int i=0;i<j.length;i++) if(j[i]!=p[i]) bad++;
        System.out.printf("INTEXACT %s:%s len=%d mismatches=%d %s%n",c,k,j.length,bad,bad==0?"BITEXACT":"FAIL");
      }
      // roundtrip: java-compressed -> java dequantize vs python golden deq (float exact already proven for py file)
    }
    // End-to-end CompressedFile quantizeAndSave + loadDequantized vs golden deq
    {
      CompressedTensors.QuantArgs qa=CompressedTensors.QuantArgs.of(4,"int"); qa.groupSize=32; qa.strategy=null; qa.symmetric=false; qa.scaleDtype=ScalarType.BFloat16; qa.normalize();
      CompressedTensors.QuantScheme s=new CompressedTensors.QuantScheme(); s.weights=qa; s.format=CompressedTensors.FORMAT_PACK;
      Map<String,Tensor> dense=new LinkedHashMap<>(); dense.put("weight",W);
      Path out=Path.of("/tmp/ct_golden/java_pack4_out.safetensors");
      Map<String,Tensor> comp=ai.huggingface.safetensors.acceleration.CompressedFile.quantizeAndSave(dense,out,s);
      System.out.println("E2E java file bytes="+Files.size(out)+" py bytes="+Files.size(Path.of("/tmp/ct_golden/pack4_asym_g32.safetensors"))+" keys="+comp.keySet());
      Map<String,Tensor> deq; try(ai.huggingface.safetensors.acceleration.CompressedFile cf=new ai.huggingface.safetensors.acceleration.CompressedFile(out)){ deq=cf.loadDequantized(); }
      System.out.println("E2E deq keys="+deq.keySet());
      byte[] gb=Files.readAllBytes(Path.of("/tmp/ct_golden/pack4_asym_g32_deq.raw")); float[] gold=new float[gb.length/4];
      for(int i=0;i<gold.length;i++) gold[i]=Float.intBitsToFloat((gb[4*i]&0xff)|((gb[4*i+1]&0xff)<<8)|((gb[4*i+2]&0xff)<<16)|((gb[4*i+3]&0xff)<<24));
      float[] jf=CompressedTensors.toFloatArray(deq.get("weight"));
      int bad=0; for(int i=0;i<gold.length;i++) if(Float.floatToRawIntBits(jf[i])!=Float.floatToRawIntBits(gold[i])) bad++;
      System.out.println("E2E deq mismatches="+bad+"/"+gold.length);
    }
  }
}
