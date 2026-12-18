"use client";

import {useEffect,useState} from "react";
import {Upload,CheckCircle2,RefreshCw} from "lucide-react";
import {apiGet,apiUpload} from "@/lib/api";

type DatasetStatus={
 available:boolean;
 rows?:number;
 columns?:number;
 missing_values?:number;
 duplicate_rows?:number;
 legitimate?:number;
 fraud?:number;
 fraud_percentage?:number;
 columns_list?:string[];
};

type DatasetDetail={summary:DatasetStatus;preview:Array<Record<string,unknown>>};

export default function DatasetPage(){
 const [summary,setSummary]=useState<DatasetStatus|null>(null);
 const [preview,setPreview]=useState<Array<Record<string,unknown>>>([]);
 const [message,setMessage]=useState("");
 const [busy,setBusy]=useState(false);
 const [checking,setChecking]=useState(false);

 async function load(){
  setChecking(true);
  setMessage("");
  try{
   const data=await apiGet<DatasetStatus>("/api/dataset/status");
   setSummary(data);
   if(data.available){
    const detail=await apiGet<DatasetDetail>("/api/dataset/summary");
    setPreview(detail.preview);
   }else{
    setPreview([]);
   }
  }catch(error){
   setMessage(error instanceof Error?error.message:"Could not check dataset status.");
  }finally{
   setChecking(false);
  }
 }

 useEffect(()=>{
  const timer=setTimeout(()=>{void load()},0);
  return ()=>clearTimeout(timer);
 },[]);

 async function upload(event:React.ChangeEvent<HTMLInputElement>){
  const file=event.target.files?.[0];
  if(!file)return;
  setBusy(true);
  setMessage("Uploading and validating CSV…");
  try{
   const response=await apiUpload<{summary:DatasetStatus}>("/api/dataset/upload",file);
   setSummary(response.summary);
   const detail=await apiGet<DatasetDetail>("/api/dataset/summary");
   setPreview(detail.preview);
   setMessage("Dataset uploaded and validated. Start training before the free backend restarts.");
  }catch(error){
   setMessage(error instanceof Error?error.message:"Upload failed.");
  }finally{
   setBusy(false);
   event.target.value="";
  }
 }

 const columns=preview.length?Object.keys(preview[0]).slice(0,10):[];
 const cards=[
  ["Rows",summary?.rows],
  ["Columns",summary?.columns],
  ["Missing values",summary?.missing_values],
  ["Duplicate rows",summary?.duplicate_rows],
 ];

 return <div className="page">
  <h1 className="page-title">Dataset explorer</h1>
  <p className="muted">European credit card transaction data</p>
  <div className="surface" style={{padding:18,marginTop:18}}>
   <div style={{display:"flex",gap:10,alignItems:"center",flexWrap:"wrap"}}>
    <label style={{display:"flex",alignItems:"center",gap:10,cursor:busy?"wait":"pointer",width:"fit-content",border:"1px solid #cfd6e1",padding:"9px 12px",borderRadius:6,fontSize:14,opacity:busy?0.6:1}}>
     <Upload size={16}/>{busy?"Uploading…":"Upload CSV"}
     <input type="file" accept=".csv,text/csv" onChange={upload} disabled={busy} hidden/>
    </label>
    <button onClick={()=>void load()} disabled={checking||busy} style={{display:"flex",alignItems:"center",gap:7,border:"1px solid #cfd6e1",borderRadius:6,padding:"9px 12px",background:"#fff",fontSize:13,cursor:"pointer"}}>
     <RefreshCw size={15}/>{checking?"Checking…":"Check dataset status"}
    </button>
   </div>
   {!checking&&summary?.available===false&&<div role="status" style={{marginTop:14,padding:12,background:"#fff7e6",border:"1px solid #f1d8a8",borderRadius:6,fontSize:13,lineHeight:1.55}}>
    <strong>No dataset is stored on the backend right now.</strong>
    <div>Render Free clears uploaded files when its service restarts or spins down. If you uploaded earlier, that copy is no longer available; please upload the CSV again. Train promptly after uploading. Upgrade to persistent storage if the upload must survive restarts.</div>
   </div>}
   {message&&<p role="status" style={{fontSize:13,color:message.includes("uploaded")?"#24835d":message.includes("Uploading")?"#667085":"#b42318"}}>{message}</p>}
  </div>
  <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:12,marginTop:12}}>
   {cards.map(([label,value])=><div className="surface" key={label} style={{padding:16}}>
    <div className="muted" style={{fontSize:12}}>{label}</div>
    <strong style={{display:"block",fontSize:22,marginTop:8}}>{value?.toLocaleString()??"—"}</strong>
   </div>)}
  </div>
  {summary?.available&&<div className="surface" style={{padding:18,marginTop:12}}>
   <div style={{display:"flex",justifyContent:"space-between"}}>
    <h2 style={{fontSize:16,margin:0}}>Dataset preview</h2>
    <span style={{fontSize:12,color:"#24835d",display:"flex",gap:5,alignItems:"center"}}><CheckCircle2 size={15}/>Validated</span>
   </div>
   <p className="muted" style={{fontSize:13}}>Legitimate: {summary.legitimate?.toLocaleString()} · Fraud: {summary.fraud?.toLocaleString()} · Fraud rate: {summary.fraud_percentage}%</p>
   <div style={{overflowX:"auto",marginTop:14}}>
    <table style={{borderCollapse:"collapse",width:"100%",fontSize:12}}>
     {columns.length>0&&<><thead><tr>{columns.map(column=><th key={column} style={{textAlign:"left",borderBottom:"1px solid #e5e9ef",padding:8}}>{column}</th>)}</tr></thead>
      <tbody>{preview.map((row,index)=><tr key={index}>{columns.map(column=><td key={column} style={{borderBottom:"1px solid #edf0f4",padding:8}}>{String(row[column]??"")}</td>)}</tr>)}</tbody>
     </>}
    </table>
   </div>
  </div>}
 </div>
}
