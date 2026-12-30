const el=id=>document.getElementById(id);
const file=el('file'),drop=el('drop'),preview=el('preview'),save=el('save');
let busy=false;
function reset() {
  if (preview.src) URL.revokeObjectURL(preview.src);
  if (save.href) URL.revokeObjectURL(save.href);
  preview.removeAttribute('src');save.removeAttribute('href');save.hidden=true;
  el('error').textContent='';el('empty').hidden=false;el('analysis').hidden=true;
  file.value='';
}
async function analyze(image) {
  if (!image || busy) return;
  reset();
  if (!/\.(png|jpe?g|webp)$/i.test(image.name) || image.size>10*1024*1024) {
    el('error').textContent='Choose a JPG, PNG or WebP image up to 10 MB.';return;
  }
  busy=true;
  el('again').disabled=true;el('empty').hidden=true;el('analysis').hidden=false;
  el('label').textContent='Checking image…';
  el('note').textContent='Running on this computer.';el('score').textContent='';
  preview.src=URL.createObjectURL(image);
  const payload=new FormData();payload.append('image',image);
  try {
    const response=await fetch('/api/predict',{method:'POST',body:payload});
    const result=await response.json();
    if (!response.ok) throw Error(result.error || 'Analysis failed.');
    el('label').textContent=result.verdict;
    if(result.score!==null) el('score').textContent='AI score  '+(100*result.score).toFixed(1)+'%';
    el('note').textContent=result.reason;
    const report={release:'IG4',file:image.name,analyzed:new Date().toISOString(),...result,score_definition:'AI score from 0 to 1. This estimate does not prove origin.'};
    save.href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
    save.hidden=false;
  } catch(e) {
    reset();el('error').textContent=e.message==='Failed to fetch'?'Restart the local app and try again.':e.message;
  } finally { busy=false;el('again').disabled=false; }
}
el('select').onclick=()=>file.click();
el('again').onclick=()=>{reset();el('select').focus();};
file.onchange=()=>analyze(file.files[0]);
document.addEventListener('paste',e=>analyze(e.clipboardData.files[0]));
for(const type of ['dragover','drop']) document.addEventListener(type,e=>e.preventDefault());
drop.ondragover=()=>drop.classList.add('active');
drop.ondragleave=()=>drop.classList.remove('active');
drop.ondrop=e=>{drop.classList.remove('active');analyze(e.dataTransfer.files[0]);};
