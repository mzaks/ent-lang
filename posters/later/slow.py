"""A server that answers /300 after 300 milliseconds (for answers.ent)."""
import http.server
import time


class Slow(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        ms = int(self.path[1:]) if self.path[1:].isdigit() else 0
        time.sleep(min(ms, 10000) / 1000)
        body = f"after {ms} ms".encode()
        try:
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def log_message(self, *_):
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", 9333), Slow).serve_forever()
