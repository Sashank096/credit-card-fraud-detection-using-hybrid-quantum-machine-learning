"use client";

import {useEffect,useState} from "react";
import {apiGet,apiPost} from "@/lib/api";

type ModelName="logistic_regression"|"random_forest"|"svm";
type DatasetStatus={available:boolean;filename?:string|null;rows:number};
type TrainingStatus={
 status:string;
 error:string|null;
 current_model:string|null;
 model_errors:Record<string,string>;
 available_models:string[];
};

const MODEL_OPTIONS:Array<{id:ModelName;label:string;note:string}>= [
 {id:"logistic_regression",label:"Logistic Regression",note:"Fast baseline; recommended first on free hosting"},
 {id:"random_forest",label:"Random Forest",note:"More resource-intensive"},
 {id:"svm",label:"Support Vector Machine",note:"Can be very slow on the full dataset"},
];

export default function TrainingPage(){
 const [status,setStatus]=useState<TrainingStatus|null>(null);
 const [dataset,setDataset]=useState<DatasetStatus|null>(null);
 const [selectedModels,setSelectedModels]=useState<ModelName[]>(["logistic_regression"]);
 const [quantum,setQuantum]=useState(false);
 const [samples,setSamples]=useState(20);
 const [error,setError]=useState("");
 const [apiError,setApiError]=useState("");
 const [submitting,setSubmitting]=useState(false);

 useEffect(()=>{
  let active=true;
  let timer:ReturnType<typeof setTimeout>;
  async function poll(){
   try{
    const [datasetStatus,trainingStatus]=await Promise.all([
     apiGet<DatasetStatus>("/api/dataset/status"),
     apiGet<TrainingStatus>("/api/models/status"),
    ]);
    if(!active)return;
    setDataset(datasetStatus);
    setStatus(trainingStatus);
    setApiError("");
   }catch(requestError){
    if(!active)return;
    setApiError(requestError instanceof Error?requestError.message:"Could not read backend status.");
   }finally{
    if(active)timer=setTimeout(poll,status?.status==="running"?4000:15000);
   }
  }
  void poll();
  return ()=>{active=false;clearTimeout(timer)};
 },[status?.status]);

 function toggleModel(model:ModelName){
  setSelectedModels(current=>current.includes(model)?current.filter(item=>item!==model):[...current,model]);
 }

 async function start(){
  setError("");
  setSubmitting(true);
  try{
   await apiPost("/api/models/train",{
    models:selectedModels,
    quantum,
    quantum_training_samples:samples,
    quantum_max_iterations:1,
   });
   setStatus(current=>current?{...current,status:"running",error:null}:current);
  }catch(requestError){
   setError(requestError instanceof Error?requestError.message:"Could not start training.");
  }finally{
   setSubmitting(false);
  }
 }

 const running=status?.status==="running";
 const canStart=dataset?.available===true&&!running&&!submitting&&(selectedModels.length>0||quantum);

 return <div className="page">
  <h1 className="page-title">Model training</h1>
  <p className="muted">Configure and run reproducible experiments</p>
  {apiError&&<div role="alert" className="surface" style={{padding:14,marginTop:14,color:"#b42318",fontSize:13}}>{apiError}</div>}
  {dataset?.available===false&&<div role="status" className="surface" style={{padding:14,marginTop:14,background:"#fff7e6",fontSize:13}}>
   No dataset is available on the backend. Upload it on the <a href="/dataset" style={{color:"#3157a4",textDecoration:"underline"}}>Dataset page</a> before training.
   Render Free clears uploads when the backend restarts.
  </div>}
  {dataset?.available&&<div className="surface" style={{padding:12,marginTop:14,fontSize:13}}>
   Dataset ready: {dataset.rows.toLocaleString()} rows{dataset.filename?` (${dataset.filename})`:""}
   {dataset.filename==="sample_creditcard_100.csv"&&<span className="muted" style={{display:"block",marginTop:5}}>Bundled synthetic demo data is active. Upload your own CSV on the <a href="/dataset" style={{color:"#3157a4",textDecoration:"underline"}}>Dataset page</a> to use your data instead.</span>}
  </div>}
  {running&&<div role="status" className="surface" style={{padding:12,marginTop:12,background:"#eef4ff",fontSize:13}}>
   Training is still in progress{status?.current_model?` (${status.current_model})`:""}. VQC simulation can take several minutes on free hosting; wait for this status to finish before starting another run.
  </div>}
  <div style={{display:"grid",gridTemplateColumns:"1.2fr 1fr",gap:12,marginTop:18}}>
   <div className="surface" style={{padding:20}}>
    <h2 style={{fontSize:16,margin:"0 0 8px"}}>Classical models</h2>
    <p className="muted" style={{fontSize:12}}>Select models to train on the current dataset.</p>
    {MODEL_OPTIONS.map(option=><label key={option.id} style={{display:"flex",gap:9,alignItems:"flex-start",borderTop:"1px solid #edf0f4",padding:"12px 0",fontSize:14}}>
     <input type="checkbox" checked={selectedModels.includes(option.id)} onChange={()=>toggleModel(option.id)} disabled={running||submitting}/>
     <span><strong>{option.label}</strong><span className="muted" style={{display:"block",fontSize:12,marginTop:3}}>{option.note}</span></span>
    </label>)}
   </div>
   <div className="surface" style={{padding:20}}>
    <h2 style={{fontSize:16,margin:"0 0 16px"}}>Quantum experiment</h2>
    <label style={{display:"flex",gap:8,fontSize:14}}>
     <input type="checkbox" checked={quantum} onChange={event=>setQuantum(event.target.checked)} disabled={running||submitting}/>
     Include VQC
    </label>
    <p className="muted" style={{fontSize:12,lineHeight:1.5}}>VQC simulation is compute-intensive and may take several minutes on free hosting. Its demo settings are kept small; start with Logistic Regression for the fastest result.</p>
    <label style={{display:"block",marginTop:16,fontSize:13}}>VQC training subset
     <select value={samples} onChange={event=>setSamples(Number(event.target.value))} disabled={running||submitting} style={{display:"block",width:"100%",padding:9,marginTop:6,border:"1px solid #d7dde7",borderRadius:5}}>
      <option value={20}>20 samples (fast demo)</option><option value={40}>40 samples</option><option value={60}>60 samples</option>
     </select>
    </label>
   </div>
  </div>
  <div className="surface" style={{padding:18,marginTop:12,display:"flex",alignItems:"center",justifyContent:"space-between",gap:16}}>
   <div>
    <strong>Training status: {status?.status??"checking backend…"}</strong>
    <p className="muted" style={{fontSize:12,margin:"5px 0"}}>{status?.current_model?`Current model: ${status.current_model}`:status?.error??(status?.model_errors&&Object.keys(status.model_errors).length?JSON.stringify(status.model_errors):"")}</p>
   </div>
   <button onClick={start} disabled={!canStart} style={{border:0,borderRadius:5,padding:"10px 16px",background:canStart?"#3157a4":"#9aa4b2",color:"#fff",cursor:canStart?"pointer":"not-allowed"}}>
    {running?"Training…":submitting?"Starting…":"Start training"}
   </button>
  </div>
  {error&&<p role="alert" style={{color:"#b42318"}}>{error}</p>}
 </div>
}
