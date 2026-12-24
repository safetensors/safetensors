import ai.huggingface.safetensors.SafeTensors;
import org.bytedeco.pytorch.Tensor;
import java.nio.file.*;
import java.util.*;
public class BenchLoadExample {
  public static void main(String[] a) throws Exception {
    Path f=Path.of(a.length>2?a[2]:"/home/muller/图片/javacpp-mini-torch-aws/grid-sm89-work/models/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors");
    long bytes=Files.size(f);
    String mode=a[0]; int threads=a.length>1?Integer.parseInt(a[1]):8;
    for(int rep=0; rep<3; rep++){
      long t0=System.nanoTime(); Map<String,Tensor> m;
      switch(mode){
        case "transpiled": m=SafeTensors.loadFile(f,false); break;
        case "default": m=SafeTensors.loadFile(f); break;
        case "true": m=SafeTensors.loadFile(f,true); break;
        case "fast": m=SafeTensors.loadFileFast(f,threads); break;
        case "fastStr": m=SafeTensors.loadFileFast(f.toString(),threads); break;
        case "strTrue": m=SafeTensors.loadFile(f.toString(),true); break;
        default: throw new IllegalArgumentException(mode);
      }
      long ms=(System.nanoTime()-t0)/1_000_000;
      System.out.printf("%s threads=%d rep=%d tensors=%d time=%d ms thr=%.2f GB/s%n", mode, threads, rep, m.size(), ms, bytes/1e9/(ms/1000.0));
      if(rep==2){
        // spot check first tensor finite
        Tensor t=m.values().iterator().next();
        System.out.println("spot first key shape0="+t.size(0)+" dtype="+t.scalar_type());
      }
    }
  }
}
