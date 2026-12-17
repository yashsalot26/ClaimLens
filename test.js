const fs=require("node:fs"), vm=require("node:vm"),assert=require("node:assert/strict");
const api=vm.runInNewContext(["model.js","engine.js"].map(f=>fs.readFileSync(f,"utf8")).join("\n")+"\n;({predict,analyze})");
assert.throws(()=>api.analyze(" "));
assert.throws(()=>api.analyze("one ".repeat(81)));
assert.throws(()=>api.analyze("🦉"));
const r=api.analyze("Building a wall on the U.S.-Mexico border will take literally years.");
assert.equal(r.effects[0].word,"will");
assert.ok(Math.abs(r.hybrid-0.8326065349491685)<1e-8);
assert.ok(Math.abs(r.effects[0].drop-0.051241206470057366)<1e-8);
if(fs.existsSync("test.tsv")){
 const claims=new Map(fs.readFileSync("test.tsv","utf8").trim().split("\n").map(s=>[s.split("\t")[0],s.split("\t")[2]]));
 const rows=fs.readFileSync("predictions.csv","utf8").trim().split("\n").slice(1);
 assert.equal(rows.length,1013);
 for(const line of rows){
   const [id,y,l,n,h]=line.split(",");
   const p=api.predict(claims.get(id));
   assert.ok(Math.abs(p.hybrid-h)<1e-8 && Math.abs(p.linear-l)<1e-8 && Math.abs(p.neural-n)<1e-8,id);
 }
 console.log("All 1,013 predictions agree with Python.");
}
console.log("Tests passed.");
