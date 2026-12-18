export const API_BASE=process.env.NEXT_PUBLIC_API_BASE_URL??"http://localhost:8000";
export async function apiGet<T>(path:string):Promise<T>{const r=await fetch(`${API_BASE}${path}`,{cache:"no-store"});if(!r.ok)throw new Error(`Request failed (${r.status})`);return r.json()}
export async function apiPost<T>(path:string,body:unknown):Promise<T>{const r=await fetch(`${API_BASE}${path}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});if(!r.ok){const d=await r.json().catch(()=>null);throw new Error(d?.detail??`Request failed (${r.status})`)}return r.json()}
