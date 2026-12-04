# Test servers (srv.sh) require an API key: every urllib request of the bench scripts sends BNK_BENCH_KEY
# (srv.sh starts the server with the same key).
import os
import urllib.request

KEY = os.environ.get("BNK_BENCH_KEY", "bnk-bench-local")
_o = urllib.request.build_opener()
_o.addheaders = [("Authorization", "Bearer " + KEY)]
urllib.request.install_opener(_o)
