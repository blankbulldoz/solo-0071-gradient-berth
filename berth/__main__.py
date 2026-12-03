import os
from .server import server


def main():
    port=int(os.environ.get('BERTH_PORT','8767'))
    service=server(os.environ.get('BERTH_DB','berth-state.sqlite3'),port)
    print(f'梯舱运行于 http://127.0.0.1:{port}',flush=True)
    try:
        service.serve_forever()
    finally:
        service.server_close()

if __name__=='__main__':
    main()
