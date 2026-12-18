"use client";

import {useEffect,useState} from "react";
import {apiGet,apiPost} from "@/lib/api";

const FEATURE_NAMES=["Time",...Array.from({length:28},(_,index)=>`V${index+1}`),"Amount"];
type PredictionResult={prediction:number;score:number|null;score_type:string|null;warning:string};

function exampleFeatures():string{
 return JSON.stringify(Object.fromEntries(FEATURE_NAMES.map(name=>[name,0])),null,2);
}

export default function PredictionPage(){
 const [models,setModels]=useState<string[]>([]);
 const [model,setModel]=useState("logistic_regression");
 const [raw,setRaw]=useState(exampleFeatures());
 const [result,setResult]=useState<PredictionResult|null>(null);
 const [error,setError]=useState("");
 const [loading,setLoading]=useState(false);

 useEffect(()=>{
  apiGet<{available_models:string[]}>("/api/models/status")
   .then(data=>{setModels(data.available_models);if(data.available_models.length)setModel(data.available_models[0])})
   .catch((requestError:Error)=>setError(requestError.message));
 },[]);

 async function submit(){
  setError("");setResult(null);
  let features:Record<string,unknown>;
  try{
   const parsed:unknown=JSON.parse(raw);
   if(typeof parsed!=="object"||parsed===null||Array.isArray(parsed))throw new Error("Enter one JSON object of transaction features.");
   features=parsed as Record<string,unknown>;
  }catch(parseError){
   setError(parseError instanceof SyntaxError?"Enter valid JSON first. Use “Insert feature template” to get the required shape.":parseError instanceof Error?parseError.message:"Invalid JSON input.");
   return;
  }
  const missing=FEATURE_NAMES.filter(name=>!(name in features));
  if(missing.length){setError(`Missing ${missing.length} required feature(s): ${missing.slice(0,6).join(", ")}${missing.length>6?"…":""}`);return}
  const nonNumeric=FEATURE_NAMES.filter(name=>typeof features[name]!=="number"||!Number.isFinite(features[name] as number));
  if(nonNumeric.length){setError(`Feature values must be finite numbers: ${nonNumeric.slice(0,6).join(", ")}`);return}
  if("Class" in features){setError("Do not include Class; it is the prediction target.");return}
  setLoading(true);
  try{
   const prediction=await apiPost<PredictionResult>("/api/predict",{model,features});
   setResult(prediction);
  }catch(requestError){setError(requestError instanceof Error?requestError.message:"Prediction request failed")}
  finally{setLoading(false)}
 }

 return <div className="page">
  <h1 className="page-title">Transaction prediction</h1>
  <p className="muted">Experimental classification only — not a bank approval system</p>
  <div className="surface" style={{padding:12,marginTop:14,fontSize:13,color:"#667085"}}>
   {models.length
    ?<>Model ready: {model}. Enter all 30 features (Time, V1–V28, and Amount); do not include Class. The prefilled zeros are only a valid template—replace them with transaction values for a meaningful test.</>
    :<>A trained model is required before prediction. Open the <a href="/training" style={{color:"#3157a4",textDecoration:"underline"}}>Training page</a> and train a model first. The backend provides a small synthetic demo dataset if no upload is available.</>}
  </div>
  <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:12,marginTop:12}}>
   <div className="surface" style={{padding:20}}>
    <label style={{fontSize:13}}>Model
     <select value={model} onChange={event=>setModel(event.target.value)} style={{display:"block",width:"100%",padding:9,marginTop:6,border:"1px solid #d7dde7",borderRadius:5}}>
      {models.length?models.map(name=><option key={name} value={name}>{name}</option>):<option value="logistic_regression">Logistic Regression (train first)</option>}
     </select>
    </label>
    <label style={{display:"block",marginTop:14,fontSize:13}}>Transaction features JSON
     <textarea value={raw} onChange={event=>setRaw(event.target.value)} style={{display:"block",width:"100%",height:240,resize:"vertical",padding:10,marginTop:6,border:"1px solid #d7dde7",borderRadius:5,fontFamily:"monospace",fontSize:12}}/>
    </label>
    <div style={{display:"flex",gap:8,flexWrap:"wrap",marginTop:12}}>
     <button onClick={()=>{setRaw(exampleFeatures());setError("")}} style={{border:"1px solid #cfd6e1",borderRadius:5,padding:"9px 12px",background:"#fff",color:"#172033"}}>Insert feature template</button>
     <button onClick={submit} disabled={loading||!models.includes(model)} style={{border:0,borderRadius:5,padding:"9px 14px",background:loading||!models.includes(model)?"#9aa4b2":"#3157a4",color:"#fff",cursor:loading?"wait":"pointer"}}>{loading?"Predicting…":"Run prediction"}</button>
    </div>
    {!models.length&&<p className="muted" style={{fontSize:12,marginTop:10}}>No trained model is available. Upload a dataset and train a model first.</p>}
    {error&&<p role="alert" style={{color:"#b42318",fontSize:13}}>{error}</p>}
   </div>
   <div className="surface" style={{padding:20}}>
    <h2 style={{fontSize:16}}>Prediction result</h2>
    {result?<><div style={{fontSize:28,fontWeight:700,color:result.prediction===1?"#b42318":"#24835d"}}>{result.prediction===1?"Potential fraud":"Likely legitimate"}</div>
     {result.score!==null&&<p className="muted">{result.score_type==="fraud_probability"?"Fraud probability":"Model decision score"}: {result.score.toFixed(6)}</p>}
     <p style={{fontSize:12,color:"#667085"}}>{result.warning}</p>
    </>:<p className="muted" style={{fontSize:13}}>Submit a valid transaction after training to see a prediction.</p>}
   </div>
  </div>
 </div>
}
