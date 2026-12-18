/* eslint-disable @typescript-eslint/no-explicit-any */
"use client";
import {useEffect,useState} from "react";
import {Upload,CheckCircle2} from "lucide-react";
import {apiGet,apiUpload} from "@/lib/api";

export default function DatasetPage(){
 const [summary,setSummary]=useState<any>(null);const [preview,setPreview]=useState<any>(null);const [message,setMessage]=useState("");const [busy,setBusy]=useState(false);
 const load=()=>apiGet<any>("/api/dataset/status").then(setSummary).catch((error:Error)=>setMessage(error.message));
 useEffect(()=>{load()},[]);
 useEffect(()=>{if(summary?.available)apiGet<any>("/api/dataset/summary").then(d=>setPreview(d.preview)).catch((error:Error)=>setMessage(error.message))},[summary]);
 async function upload(e:React.ChangeEvent<HTMLInputElement>){const file=e.target.files?.[0];if(!file)return;setBusy(true);setMessage("Uploading and validating CSV…");try{const d=await apiUpload<any>("/api/dataset/upload",file);setSummary(d.summary);setMessage("Dataset uploaded and validated")}catch(error){setMessage(error instanceof Error?error.message:"Upload failed")}finally{setBusy(false);e.target.value=""}}
 return <div className="page"><h1 className="page-title">Dataset explorer</h1><p className="muted">European credit card transaction data</p>
 <div className="surface" style={{padding:18,marginTop:18}}><label style={{display:"flex",alignItems:"center",gap:10,cursor:busy?"wait":"pointer",width:"fit-content",border:"1px solid #cfd6e1",padding:"9px 12px",borderRadius:6,fontSize:14,opacity:busy?0.6:1}}><Upload size={16}/>{busy?"Uploading…":"Upload CSV"}<input type="file" accept=".csv,text/csv" onChange={upload} disabled={busy} hidden/></label>{message&&<p role="status" style={{fontSize:13,color:message.includes("uploaded")?"#24835d":message.includes("Uploading")?"#667085":"#b42318"}}>{message}</p>}{summary?.available===false&&!message&&<p className="muted" style={{fontSize:13}}>No dataset is loaded. Upload the Kaggle CSV to explore and train models.</p>}</div>
 <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:12,marginTop:12}}>{[["Rows",summary?.rows],["Columns",summary?.columns],["Missing values",summary?.missing_values],["Duplicates",summary?.duplicate_rows]].map(([k,v])=><div className="surface" key={k as string} style={{padding:16}}><div className="muted" style={{fontSize:12}}>{k}</div><strong style={{display:"block",fontSize:22,marginTop:8}}>{v?.toLocaleString()??"—"}</strong></div>)}</div>
 {summary?.available&&<div className="surface" style={{padding:18,marginTop:12}}><div style={{display:"flex",justifyContent:"space-between"}}><h2 style={{fontSize:16,margin:0}}>Dataset preview</h2><span style={{fontSize:12,color:"#24835d",display:"flex",gap:5,alignItems:"center"}}><CheckCircle2 size={15}/>Validated</span></div><div style={{overflowX:"auto",marginTop:14}}><table style={{borderCollapse:"collapse",width:"100%",fontSize:12}}>{preview&&<><thead><tr>{Object.keys(preview[0]??{}).slice(0,10).map(k=><th key={k} style={{textAlign:"left",borderBottom:"1px solid #e5e9ef",padding:8}}>{k}</th>)}</tr></thead><tbody>{preview.map((r:any,i:number)=><tr key={i}>{Object.keys(r).slice(0,10).map(k=><td key={k} style={{borderBottom:"1px solid #edf0f4",padding:8}}>{String(r[k])}</td>)}</tr>)}</tbody></>}</table></div></div>}
 </div>
}
