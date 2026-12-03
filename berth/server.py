from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
from urllib.parse import urlsplit
from .storage import Store
from .routes import ACTIONS,execute_action,overview
from .respond import send
from .errors import DomainError

WEB=Path(__file__).parent/'web'
STATIC={'/':('index.html','text/html'),'/berth.css':('berth.css','text/css'),'/app.js':('app.js','text/javascript'),'/forms.js':('forms.js','text/javascript'),'/view.js':('view.js','text/javascript'),'/api.js':('api.js','text/javascript')}


def handler_for(store):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/api/berth/overview':
                send(self,200,overview(store))
            elif path in STATIC:
                name,mime=STATIC[path]
                send(self,200,(WEB/name).read_bytes(),mime+'; charset=utf-8')
            else:
                send(self,404,{'error':'入口不存在'})

        def do_POST(self):
            path=urlsplit(self.path).path
            action=path.removeprefix('/api/berth/')
            if not path.startswith('/api/berth/') or action not in ACTIONS:
                send(self,404,{'error':'操作不存在'}); return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 1<=size<=2_000_000:
                    raise DomainError('请求长度无效')
                body=json.loads(self.rfile.read(size))
                if not isinstance(body,dict):
                    raise DomainError('请求必须为对象')
                send(self,200,execute_action(store,action,body))
            except (DomainError,KeyError,TypeError,ValueError,OverflowError):
                import sys
                exc=sys.exc_info()[1]
                send(self,400,{'error':str(exc) if isinstance(exc,DomainError) else '输入格式或数值无效'})
    return Handler


def server(path,port):
    return ThreadingHTTPServer(('127.0.0.1',port),handler_for(Store(path)))
