export async function request(action, body) {
  const options=body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{};
  const response=await fetch('/api/berth/'+action,options);
  const data=await response.json();
  if (!response.ok) throw new Error(data.error||'服务请求失败');
  return data;
}
