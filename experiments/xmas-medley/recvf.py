# takes the app's exports from my own test page: PUT /name.wav -> r/name.wav
import http.server,os,re
D=os.path.dirname(os.path.abspath(__file__))+'/'; os.makedirs(D,exist_ok=True)
class H(http.server.BaseHTTPRequestHandler):
    def cors(s): s.send_header('Access-Control-Allow-Origin','http://localhost:8790'); s.send_header('Access-Control-Allow-Methods','PUT'); s.end_headers()
    def do_OPTIONS(s): s.send_response(204); s.cors()
    def do_PUT(s):
        n=s.path[1:]; ok=re.fullmatch(r'[\w-]+\.f32',n); b=s.rfile.read(int(s.headers['Content-Length'])); 
        if ok: open(D+n,'wb').write(b)
        s.send_response(200 if ok else 400); s.cors()
    def log_message(s,*a): pass
http.server.ThreadingHTTPServer(('127.0.0.1',8796),H).serve_forever()
