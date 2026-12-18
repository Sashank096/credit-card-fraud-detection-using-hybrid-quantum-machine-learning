/* eslint-disable @typescript-eslint/no-explicit-any */
"use client";
import {useEffect,useState} from "react";
import {apiGet,apiPost} from "@/lib/api";
export default function TrainingPage(){
 const [status,setStatus]=useState<any>(null);const [quantum,setQuantum]=useState(true);const [samples,setSamples]=useState(200);const [error,setError]=useState("");
 const refresh=()=>apiGet<any>("/api/models/status").then(setStatus).catch(()=>null);
 useEffect(()=>{refresh();const id=setInterval(refresh,3000);return()=>clearInterval(id)},[]);
 async function start(){setError("");try{await apiPost("/api/models/train",{models:["logistic_regression","random_forest","svm"],quantum,quantum_training_samples:samples,quantum_max_iterations:30});await refresh()}catch(e:any){setError(e.message)}}
 return <div className="page"><h1 className="page-title">Model training</h1><p className="muted">Configure and run reproducible experiments</p>
 <div style={{display:"grid",gridTemplateColumns:"1.2fr 1fr",gap:12,marginTop:18}}><div className="surface" style={{padding:20}}><h2 style={{fontSize:16,margin:"0 0 16px"}}>Classical models</h2>{["Logistic Regression","Random Forest","Support Vector Machine"].map(n=><label key={n} style={{display:"flex",gap:8,borderTop:"1px solid #edf0f4",padding:"11px 0",fontSize:14}}><input type="checkbox" defaultChecked readOnly/>{n}</label>)}</div><div className="surface" style={{padding:20}}><h2 style={{fontSize:16,margin:"0 0 16px"}}>Quantum experiment</h2><label style={{display:"flex",gap:8,fontSize:14}}><input type="checkbox" checked={quantum} onChange={e=>setQuantum(e.target.checked)}/>Include VQC</label><label style={{display:"block",marginTop:16,fontSize:13}}>Training subset<select value={samples} onChange={e=>setSamples(Number(e.target.value))} style={{display:"block",width:"100%",padding:9,marginTop:6,border:"1px solid #d7dde7",borderRadius:5}}><option value={100}>100 samples</option><option value={200}>200 samples</option><option value={500}>500 samples</option><option value={1000}>1,000 samples</option></select></label></div></div>
 <div className="surface" style={{padding:18,marginTop:12,display:"flex",alignItems:"center",justifyContent:"space-between"}}><div><strong>Training status: {status?.status??"idle"}</strong><p className="muted" style={{fontSize:12,margin:"5px 0"}}>{status?.error??"No training error"}</p></div><button onClick={start} disabled={status?.status==="running"} style={{border:0,borderRadius:5,padding:"10px 16px",background:status?.status==="running"?"#9aa4b2":"#3157a4",color:"#fff",cursor:"pointer"}}>{status?.status==="running"?"Training…":"Start training"}</button></div>{error&&<p style={{color:"#b42318"}}>{error}</p>}
 </div>
}
