"""Thin command wrapper. Run from the repository root with uv."""
import argparse
import logging
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .study import DATA, LOGS, ORDER, RESULTS, ROOT, RUNS, read, save


def dashboard_server(port):
    """Expose the static site and one local event feed only on loopback."""
    class Local(SimpleHTTPRequestHandler):
        # Persistent connections keep large snapshot transfers separate from socket
        # teardown. Each response needs its exact byte length, including live events.
        # https://docs.python.org/3.12/library/http.server.html#http.server.BaseHTTPRequestHandler.protocol_version
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            if self.path.split("?")[0]=="/live.json":
                content=(LOGS/"live.json").read_bytes() if (LOGS/"live.json").exists() else b"{}"
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control","no-store")
                self.end_headers()
                self.wfile.write(content)
            else:
                super().do_GET()
    return ThreadingHTTPServer(("127.0.0.1", port), partial(Local, directory=str(ROOT / "docs")))


def dashboard(port):
    """Close the listening socket when the dashboard stops."""
    with dashboard_server(port) as server:
        print(f"Local dashboard http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


def resolve(args):
    """Map convenient CLI names back to permanent IDs without overwriting an arm."""
    if args.run:
        return RUNS[args.run.zfill(2).upper()]
    if args.staged:
        return RUNS["18"]
    for rid in ORDER:
        if rid=="L":
            continue
        r=RUNS[rid]
        if (r["mode"]==args.mode and r["levels"]==args.levels and r["seed"]==args.seed
            and r.get("generator","chunked")==args.generator):
            return r
    raise SystemExit("No registered arm matches these flags. Use --run ID.")


def main():
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    # Preserve the traceback locally if a subprocess fails between training log entries.
    def record_exception(kind,error,tb):
        # A broken archive or report must not initialize the accelerator runtime.
        if sys.argv[1:2] in (["report"], ["status"], ["dashboard"]):
            return sys.__excepthook__(kind, error, tb)
        import traceback

        from .runtime import log
        log("".join(traceback.format_exception(kind,error,tb)))
    sys.excepthook=record_exception
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["prepare","train","evaluate","generate","dashboard","report",
                                     "staged","publish","queue","status","dev","tune","extend"])
    p.add_argument("action",nargs="?")
    p.add_argument("--run")
    p.add_argument("--model-id",type=int,default=0)
    p.add_argument("--mode",choices=["prompt","static","token","direct"],default="prompt")
    p.add_argument("--levels",type=int,choices=[0,1,2],default=2)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--generator",choices=["chunked","dense"],default="chunked")
    p.add_argument("--prompt",default="Once upon a time")
    p.add_argument("--temperature",type=float,default=0.,help="Positive for sampling, zero for greedy")
    p.add_argument("--top-k",type=int,default=40)
    p.add_argument("--sample-seed",type=int,default=0)
    p.add_argument("--folder",type=Path)
    p.add_argument("--micro",type=int,default=32,choices=[1,2,4,8,16,32])
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--until",help="Stop after this run ID")
    a=p.parse_args()
    a.staged=a.command=="staged"
    if a.staged:
        a.command=a.action
    if a.command=="prepare":
        from .data import prepare
        manifest=prepare(DATA)
        save(RESULTS/"data.json",manifest)
        print(manifest)
    elif a.command=="dashboard":
        dashboard(a.port)
    elif a.command=="report":
        from .report import report
        report()
    elif a.command=="status":
        from .report import raw_rows
        for r in raw_rows():
            print(r["id"],r["name"],r["status"])
    elif a.command=="queue":
        from .release import queue
        queue(a.until)
    elif a.command=="publish":
        from .release import publish
        publish(a.run)
    elif a.command=="generate":
        from .data import encode
        from .networks import complete, load
        r=read(a.folder/"run.json") if a.folder else resolve(a)
        root=a.folder or DATA
        net=load(r,folder=a.folder)
        ids=encode(root,a.prompt)
        if len(ids)>=128:
            raise SystemExit("The prompt exceeds 126 BPE tokens. Use a shorter prompt.")
        complete(r,net,[ids],index=a.model_id,root=root,temperature=a.temperature,
                 top_k=a.top_k,sample_seed=a.sample_seed)
    elif a.command=="evaluate":
        from .evaluate import evaluate
        evaluate(resolve(a),a.micro)
    elif a.command=="dev":
        from .evaluate import development
        development(resolve(a),a.micro)
    elif a.command=="tune":
        from .release import tune
        tune()
    elif a.command=="extend":
        from .release import extend
        extend()
    elif a.command=="train":
        from .train import train
        try:
            train(resolve(a),a.micro)
        except ArithmeticError as error:
            # Divergence or no development improvement: a valid tuning outcome (+inf), not a crash.
            from .runtime import log
            log(f"Training stopped: {error}")
            raise SystemExit(3) from error
    elif a.staged and a.command in ("train-llms","train-hypernetworks","train-hyperhypernetwork"):
        from .train import train
        for rid in {"train-llms":["02","06","10"],"train-hypernetworks":["15","16","17"],
                    "train-hyperhypernetwork":["18"]}[a.command]:
            train(RUNS[rid],a.micro)
    else:
        p.error("Use staged train-llms, train-hypernetworks, train-hyperhypernetwork, evaluate or generate.")


if __name__=="__main__":
    main()
