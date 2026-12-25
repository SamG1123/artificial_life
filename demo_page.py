"""The demo's chat page and API-key check, shared by both demo servers.

With DEMO_API_KEY set, open the page as http://host:port/?api_key=<value>.
"""

from __future__ import annotations

import hmac
import os


def key_ok(given: str | None) -> bool:
    """True if no DEMO_API_KEY is set, or *given* matches it."""
    key = os.getenv("DEMO_API_KEY")
    return not key or hmac.compare_digest((given or "").encode(), key.encode())


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Artificial Life Demo</title>
  <style>
    :root{--bg:#0b1020;--panel:#0f1724;--muted:#9aa4b2;--accent:#60dbff}
    body{margin:0;font-family:Inter,Segoe UI,Arial,sans-serif;background:linear-gradient(180deg,#071025,#0b1020);color:#e6eef8}
    .app{max-width:960px;margin:28px auto;padding:18px;display:flex;gap:16px}
    .col{flex:1}
    .panel{background:linear-gradient(180deg,rgba(255,255,255,0.02),rgba(255,255,255,0.01));border:1px solid rgba(255,255,255,0.04);border-radius:12px;overflow:hidden}
    header{padding:14px 16px;border-bottom:1px solid rgba(255,255,255,0.02)}
    h1{margin:0;font-size:18px}
    .messages{height:64vh;padding:12px;overflow:auto;display:flex;flex-direction:column;gap:8px}
    .msg{max-width:78%;padding:10px 12px;border-radius:10px;white-space:pre-wrap}
    .msg.user{align-self:flex-end;background:linear-gradient(90deg,#073642,#0b4b5c);}
    .msg.agent{align-self:flex-start;background:linear-gradient(90deg,#0b2a3a,#103146);}
    .composer{display:flex;gap:10px;padding:12px;border-top:1px solid rgba(255,255,255,0.02)}
    textarea{flex:1;height:56px;border-radius:8px;padding:10px;border:1px solid rgba(255,255,255,0.03);background:#071220;color:inherit}
    button{background:var(--accent);border:none;padding:10px 16px;border-radius:8px;color:#04202a;font-weight:700}
    .status{padding:12px;display:flex;flex-direction:column;gap:8px}
    .stat{font-size:13px;color:var(--muted)}
    .small{font-size:12px;color:var(--muted)}
    @media(max-width:900px){.app{flex-direction:column}.messages{height:50vh}}
  </style>
</head>
<body>
  <div class="app">
    <div class="col panel">
      <header><h1>Artificial Life — Demo</h1></header>
      <div id="messages" class="messages" aria-live="polite"></div>
      <div class="composer">
        <textarea id="input" placeholder="Say something..." aria-label="Message"></textarea>
        <button id="send">Send</button>
      </div>
    </div>
    <div style="width:260px" class="panel">
      <header><h1>Status</h1></header>
      <div id="status" class="status small">Loading...</div>
      <div style="padding:12px;border-top:1px solid rgba(255,255,255,0.02)"><div class="small">Tips: Use the WebSocket (fast) or HTTP endpoints. Set DEMO_API_KEY for access control.</div></div>
    </div>
  </div>

  <script>
    const messagesEl=document.getElementById('messages');const statusEl=document.getElementById('status');const inputEl=document.getElementById('input');const sendEl=document.getElementById('send');let lastId=0;let ws=null;const apiKey=new URLSearchParams(location.search).get('api_key')||'';const authHeaders=apiKey?{'x-api-key':apiKey}:{};const seen=new Set();

    function addMessage(role,text,ts,id){if(id!==undefined){if(seen.has(id))return;seen.add(id)}const d=document.createElement('div');d.className='msg '+role;d.textContent=text;const wrap=document.createElement('div');wrap.appendChild(d);messagesEl.appendChild(d);messagesEl.scrollTop=messagesEl.scrollHeight}

    async function fetchStatus(){try{const r=await fetch('/status',{headers:authHeaders});if(!r.ok)throw r;const j=await r.json();statusEl.innerHTML='';for(const k of ['mode','brain_state','mood','current_goal','memory_events']){const v=j[k]===undefined?'-':j[k];const el=document.createElement('div');el.className='stat';el.textContent=k.replace('_',' ')+': '+String(v);statusEl.appendChild(el)}}catch(e){statusEl.textContent='Status unavailable'}}

    async function fetchMessages(){try{const r=await fetch('/messages?after='+lastId,{headers:authHeaders});if(!r.ok)throw r;const j=await r.json();for(const m of j.messages){addMessage(m.role,m.text,m.ts,m.id);lastId=Math.max(lastId,m.id)}}catch(e){}
    }

    function connectWS(){try{const proto=(location.protocol==='https:'?'wss':'ws');const url=proto+'://'+location.host+'/ws'+(apiKey?('?api_key='+encodeURIComponent(apiKey)): '');ws=new WebSocket(url);ws.onmessage=(ev)=>{try{const d=JSON.parse(ev.data);if(d.type==='message'){addMessage(d.message.role,d.message.text,d.message.ts,d.message.id);lastId=Math.max(lastId,d.message.id)}}catch(e){console.warn(e)}};ws.onopen=()=>{console.log('ws open')};ws.onclose=()=>{console.log('ws close');setTimeout(connectWS,3000)}}catch(e){console.warn('ws failed',e)} }

    async function send(){const text=inputEl.value.trim();if(!text) return;inputEl.value='';if(ws && ws.readyState===WebSocket.OPEN){ws.send(JSON.stringify({text}));}else{await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json',...authHeaders},body:JSON.stringify({text})});await fetchMessages();}}

    sendEl.addEventListener('click',send);inputEl.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send()}});
    connectWS();fetchStatus();fetchMessages();setInterval(fetchStatus,3000);setInterval(fetchMessages,1500);
  </script>
</body>
</html>
"""
