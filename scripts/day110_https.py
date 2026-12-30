"""Loopback-only rehearsal. Temporary certificate and private key stay in memory."""
import ipaddress
import json
import subprocess
from datetime import datetime, timedelta, timezone

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec


def main():
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(minutes=10))
        .add_extension(x509.SubjectAlternativeName([
            x509.IPAddress(ipaddress.ip_address("127.0.0.1"))
        ]), critical=False)
        .sign(key, hashes.SHA256())
    )
    pem = serialization.Encoding.PEM
    payload = {
        "cert": cert.public_bytes(pem).decode(),
        "key": key.private_bytes(pem, serialization.PrivateFormat.PKCS8,
                                 serialization.NoEncryption()).decode(),
    }
    subprocess.run(["node", "-e", PROBE], input=json.dumps(payload),
                   text=True, check=True, timeout=20)


PROBE = """
const https=require('node:https'), http=require('node:http')
const assert=require('node:assert/strict')
const tls=JSON.parse(require('node:fs').readFileSync(0,'utf8'))
const server=https.createServer({...tls,minVersion:'TLSv1.2'},(req,res)=>{
  if(req.method!=='GET'||req.url!=='/')return res.writeHead(404).end()
  const upstream=http.get('http://127.0.0.1:3106/',r=>{
    res.writeHead(r.statusCode,r.headers)
    r.pipe(res)
  })
  upstream.on('error',()=>res.writeHead(502).end())
})
server.listen(0,'127.0.0.1',()=>{
  https.get({host:'127.0.0.1',port:server.address().port,ca:tls.cert,
             rejectUnauthorized:true,agent:false},r=>{
    assert.equal(r.socket.authorized,true)
    assert.equal(r.statusCode,200)
    assert.equal(r.headers['x-frame-options'],'DENY')
    assert.equal(r.headers['referrer-policy'],'no-referrer')
    assert.match(r.headers['permissions-policy'],/microphone=\\(\\)/)
    assert.match(r.headers['content-security-policy'],/frame-ancestors 'none'/)
    let page=''
    r.on('data',part=>page+=part)
    r.on('end',()=>{
      assert.match(page,/MADHU/)
      console.log('PASS verified local HTTPS and dashboard response headers')
      server.close()
    })
  })
})
"""


if __name__ == "__main__":
    main()
