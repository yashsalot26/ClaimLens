"use strict";
// Reproduce sklearn's sublinear TF, smoothed IDF and L2 normalization.
function vector(terms, dict) {
  const counts = new Map();
  for (const t of terms) if (Object.hasOwn(dict,t))
    counts.set(t, (counts.get(t)||0)+1);
  const entries = Array.from(counts, ([t,n]) => {
    const [i,idf] = dict[t];
    return [i,(1+Math.log(n))*idf];
  });
  const norm = Math.sqrt(entries.reduce((sum,[i,x])=>sum+x*x,0))||1;
  return entries.map(([i,x])=>[i,x/norm]);
}
function representations(text) {
  const lower = text.toLowerCase();
  const words = lower.match(/[\p{L}\p{N}_]{2,}/gu)||[];
  const terms = words.concat(words.slice(1).map((w,i)=>words[i]+" "+w));
  const grams = [];
  for(const token of lower.trim().split(/\s+/).filter(Boolean)){
    const s = Array.from(" "+token+" ");
    for(let n=3;n<=5;n++){
      for(let j=0;j+n<=s.length;j++) grams.push(s.slice(j,j+n).join(""));
      if(n>=s.length) break;
    }
  }
  return [vector(terms,model.word),vector(grams,model.char)];
}
const sigmoid = x=>1/(1+Math.exp(-x));
function predict(text){
  const [w,c] = representations(text);
  const linear = sigmoid(w.reduce((z,[i,x])=>z+x*model.linear[i],model.bias));
  const hidden = model.offsets.slice();
  for(const [i,x] of c) for(let j=0;j<hidden.length;j++)
    hidden[j]+=x*model.hidden[i][j];
  const neural = sigmoid(hidden.reduce((z,h,j)=>z+Math.max(0,h)*model.output[j],model.intercept));
  return {linear,neural,hybrid:model.weight*linear+(1-model.weight)*neural,known:w.length+c.length};
}
function analyze(text){
  const words=text.trim().split(/\s+/);
  if(!text.trim()||words.length>80||text.length>800) throw Error("Enter a claim of 1 to 80 words, up to 800 characters.");
  const result=predict(text);
  if(!result.known) throw Error("No familiar features found. Try a short English statement.");
  result.effects=words.map((word,i)=>{
    const edited=words.filter((_,j)=>i!==j).join(" ");
    return {word,index:i,drop:result.hybrid-predict(edited).hybrid};
  }).sort((a,b)=>Math.abs(b.drop)-Math.abs(a.drop));
  return result;
}
