import json


def send(handler,status,data,mime='application/json; charset=utf-8'):
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False).encode() if mime.startswith('application/json') else data
    handler.send_response(status)
    handler.send_header('Content-Type',mime)
    handler.send_header('Content-Length',str(len(payload)))
    handler.send_header('Cache-Control','no-store')
    handler.end_headers()
    handler.wfile.write(payload)
