export const API_BASE=process.env.NEXT_PUBLIC_API_BASE_URL??"http://localhost:8000";

const RETRY_DELAYS=[1000,3000,7000,12000,20000];
const RETRYABLE_STATUSES=new Set([502,503,504]);

function wait(ms:number):Promise<void>{
 return new Promise(resolve=>setTimeout(resolve,ms));
}

function networkMessage():string{
 return "The API could not be reached. The free backend may be waking up; wait about a minute and try again.";
}

async function getWithWakeRetry(path:string):Promise<Response>{
 for(let attempt=0;;attempt++){
  try{
   const response=await fetch(`${API_BASE}${path}`,{cache:"no-store"});
   if(!RETRYABLE_STATUSES.has(response.status)||attempt>=RETRY_DELAYS.length)return response;
  }catch(error){
   if(attempt>=RETRY_DELAYS.length)throw new Error(networkMessage(),{cause:error});
  }
  await wait(RETRY_DELAYS[attempt]);
 }
}

async function postJson(path:string,body:unknown):Promise<Response>{
 try{
  return await fetch(`${API_BASE}${path}`,{
   method:"POST",
   headers:{"Content-Type":"application/json"},
   body:JSON.stringify(body),
  });
 }catch(error){
  throw new Error(networkMessage(),{cause:error});
 }
}

export async function apiGet<T>(path:string):Promise<T>{
 const response=await getWithWakeRetry(path);
 if(!response.ok){
  const data=await response.json().catch(()=>null);
  throw new Error(data?.detail??`API request failed (${response.status})`);
 }
 return response.json();
}

export async function apiPost<T>(path:string,body:unknown):Promise<T>{
 const response=await postJson(path,body);
 if(!response.ok){
  const data=await response.json().catch(()=>null);
  throw new Error(data?.detail??`API request failed (${response.status})`);
 }
 return response.json();
}

export async function apiUpload<T>(path:string,file:File):Promise<T>{
 for(let attempt=0;;attempt++){
  try{
   const form=new FormData();
   form.append("file",file);
   const response=await fetch(`${API_BASE}${path}`,{method:"POST",body:form});
   if(RETRYABLE_STATUSES.has(response.status)&&attempt<RETRY_DELAYS.length){
    await wait(RETRY_DELAYS[attempt]);
    continue;
   }
   if(!response.ok){
    const data=await response.json().catch(()=>null);
    throw new Error(data?.detail??`API request failed (${response.status})`);
   }
   return response.json();
  }catch(error){
   if(error instanceof Error&&!(error instanceof TypeError))throw error;
   if(attempt>=RETRY_DELAYS.length)throw new Error(networkMessage(),{cause:error});
   await wait(RETRY_DELAYS[attempt]);
  }
 }
}
