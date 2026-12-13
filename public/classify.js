"use strict";
let engine;
async function openModel(){
  if(!window.ort) throw Error("Inference engine unavailable. Reload the page.");
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths=location.origin+"/model/";
  return ort.InferenceSession.create('/model/compare.onnx',{executionProviders:['wasm']});
}
async function scoreImage(file,caption){
  if(!file || !file.size || file.size>8*1024*1024)throw Error("Choose a JPEG, PNG or WebP file up to 8 MiB.");
  const img=await createImageBitmap(file);
  const canvas=document.createElement('canvas');
  canvas.width=canvas.height=224;
  const ctx=canvas.getContext('2d');
  const scale=256/Math.min(img.width,img.height);
  ctx.imageSmoothingQuality='high';
  ctx.drawImage(img,112-scale*img.width/2,112-scale*img.height/2,scale*img.width,scale*img.height);
  img.close();
  const pixels=ctx.getImageData(0,0,224,224).data, size=224*224;
  const input=new Float32Array(size*3);
  for(let i=0;i<size;i++)for(let c=0;c<3;c++)
    input[c*size+i]=(pixels[4*i+c]/255-[.485,.456,.406][c])/[.229,.224,.225][c];
  const words=new Float32Array(1024);
  for(const word of caption.toLowerCase().replace(/https?:\/\/\S+|@\w+/g,' ').match(/[a-z0-9]{2,}/g)||[]){
    let pos=0;
    for(const ch of word) pos=(pos*31+ch.charCodeAt(0))%1024;
    words[pos]++;
  }
  const norm=Math.hypot(...words);
  if(norm)for(let i=0;i<words.length;i++)words[i]/=norm;
  try{
    engine ||= openModel();
    const session=await engine;
    const result=await session.run({
      image:new ort.Tensor('float32',input,[1,3,224,224]),
      words:new ort.Tensor('float32',words,[1,1024]),
      mask:new ort.Tensor('float32',Float32Array.of(Number(norm>0),1),[1,2])
    });
    const [gated,late,image]=result.scores.data;
    if(![gated,late,image].every(Number.isFinite)) throw Error('Invalid result');
    return {probability_informative:gated,comparison:{late_fusion:late,image_only:image},
      text_status:norm?'used':caption.trim()?'unrecognized':'omitted'};
  }catch(error){
    engine=undefined;
    throw Error("Model could not run. Check your connection, use a current browser and retry.");
  }
}
