"use client";

import { useEffect, useState } from "react";
import { Database, ShieldCheck, Activity, TriangleAlert } from "lucide-react";
import { apiGet } from "@/lib/api";

type Status={available:boolean;rows:number;fraud:number;legitimate:number;fraud_percentage:number};

export default function Dashboard(){
 const [data,setData]=useState<Status|null>(null);
 const [health,setHealth]=useState<{status:string;training_status:string}|null>(null);
 useEffect(()=>{apiGet<Status>("/api/dataset/status").then(setData).catch(()=>setData({available:false,rows:0,fraud:0,legitimate:0,fraud_percentage:0}));apiGet<{status:string;training_status:string}>("/api/health").then(setHealth).catch(()=>null)},[]);
 const cards=[{label:"Dataset status",value:data?.available?"Validated":"Not loaded",icon:Database},{label:"Evaluated transactions",value:data?.rows?.toLocaleString()??"—",icon:Activity},{label:"Legitimate",value:data?.legitimate?.toLocaleString()??"—",icon:ShieldCheck},{label:"Fraud cases",value:data?.fraud?.toLocaleString()??"—",icon:TriangleAlert}];
 return <div className="page"><div style={{display:"flex",justifyContent:"space-between",alignItems:"end",marginBottom:20}}><div><h1 className="page-title">Fraud intelligence overview</h1><p className="muted" style={{margin:0}}>Credit card transaction classification</p></div><span className="surface" style={{padding:"8px 12px",fontSize:13,color:"#526176"}}>API: {health?.status==="ok"?"Connected":"Unavailable"} · Training: {health?.training_status??"unknown"}</span></div>
 <div style={{display:"grid",gridTemplateColumns:"repeat(4,minmax(0,1fr))",gap:12}}>{cards.map(({label,value,icon:Icon})=><div className="surface" key={label} style={{padding:18}}><div style={{display:"flex",justifyContent:"space-between",color:"#667085",fontSize:13}}><span>{label}</span><Icon size={18}/></div><div style={{fontSize:26,fontWeight:700,marginTop:14,color:"#10213d"}}>{value}</div></div>)}</div>
 <div style={{display:"grid",gridTemplateColumns:"1.4fr 1fr",gap:12,marginTop:12}}><div className="surface" style={{padding:20}}><h2 style={{fontSize:16,margin:"0 0 14px"}}>Model coverage</h2>{[["Logistic Regression","Class-balanced linear baseline"],["Random Forest","Balanced ensemble classifier"],["Support Vector Machine","RBF kernel classifier"],["Variational Quantum Classifier","Four-qubit simulator experiment"]].map(([name,detail])=><div key={name} style={{display:"flex",justifyContent:"space-between",borderTop:"1px solid #edf0f4",padding:"12px 0",fontSize:14}}><span style={{fontWeight:600}}>{name}</span><span className="muted">{detail}</span></div>)}</div><div className="surface" style={{padding:20}}><h2 style={{fontSize:16,margin:"0 0 14px"}}>Dataset concentration</h2><div style={{height:8,background:"#edf1f5",borderRadius:4,overflow:"hidden"}}><div style={{height:"100%",width:`${data?.fraud_percentage??0}%`,background:"#b42318",minWidth:data?.available?2:0}}/></div><div style={{display:"flex",justifyContent:"space-between",marginTop:10,fontSize:13}}><span>Fraud percentage</span><strong>{data?.fraud_percentage?.toFixed(4)??"0"}%</strong></div><p className="muted" style={{fontSize:12,marginTop:18}}>Metrics remain unavailable until a dataset is uploaded and models are trained.</p></div></div>
 </div>
}
